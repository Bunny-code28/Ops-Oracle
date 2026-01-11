"""
LogSage Local LLM Trainer

Handles:
- Training loop with multi-task learning
- Validation and metrics
- Checkpointing and early stopping
- Learning rate scheduling
"""

import os
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np
from collections import defaultdict

from .model_architecture import LogErrorDetectorLLM, LogErrorDetectorConfig
from .tokenizer_utils import LogTokenizer
from .dataset import LogErrorDataset, LogDatasetBuilder, create_data_loaders


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance in error detection
    
    Reduces loss for well-classified examples, focusing on hard negatives
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class LogLLMTrainer:
    """
    Trainer for the LogErrorDetectorLLM model
    
    Features:
    - Multi-task learning (error detection, type classification, severity)
    - Focal loss for imbalanced error detection
    - Gradient accumulation for larger effective batch sizes
    - Mixed precision training (if available)
    - Comprehensive logging and checkpointing
    """
    
    def __init__(
        self,
        model: LogErrorDetectorLLM,
        tokenizer: LogTokenizer,
        output_dir: str = "./checkpoints",
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        gradient_accumulation_steps: int = 4,
        max_grad_norm: float = 1.0,
        use_focal_loss: bool = True,
        device: Optional[str] = None
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        
        # Setup device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🖥️  Using device: {self.device}")
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Loss functions
        if use_focal_loss:
            self.error_detection_loss = FocalLoss(alpha=0.75, gamma=2.0)
        else:
            # Weighted cross entropy for imbalanced classes
            self.error_detection_loss = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0]).to(self.device))
        
        self.error_type_loss = nn.CrossEntropyLoss()
        self.severity_loss = nn.CrossEntropyLoss()
        self.confidence_loss = nn.BCELoss()
        
        # Task weights for multi-task learning
        self.task_weights = {
            'error_detection': 1.0,
            'error_type': 0.5,
            'severity': 0.3,
            'confidence': 0.2
        }
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Training state
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.training_history = defaultdict(list)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
    
    def _create_optimizer(self) -> AdamW:
        """Create optimizer with weight decay fix"""
        # Don't apply weight decay to bias and LayerNorm
        no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
        
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': self.weight_decay
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0
            }
        ]
        
        return AdamW(optimizer_grouped_parameters, lr=self.learning_rate)
    
    def compute_loss(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-task loss
        
        Returns:
            total_loss: Combined weighted loss
            loss_dict: Individual loss components for logging
        """
        loss_dict = {}
        
        # 1. Error detection loss (per-token)
        error_logits = outputs['error_logits']  # (batch, seq, 2)
        error_labels = batch['error_labels'].to(self.device)  # (batch, seq)
        attention_mask = batch['attention_mask'].to(self.device)
        
        # Flatten for loss computation
        active_loss = attention_mask.view(-1) == 1
        active_logits = error_logits.view(-1, 2)[active_loss]
        active_labels = error_labels.view(-1)[active_loss]
        
        if active_logits.size(0) > 0:
            error_det_loss = self.error_detection_loss(active_logits, active_labels)
        else:
            error_det_loss = torch.tensor(0.0, device=self.device)
        
        loss_dict['error_detection'] = error_det_loss.item()
        
        # 2. Error type classification loss
        error_type_logits = outputs['error_type_logits']  # (batch, num_types)
        error_type_labels = batch['error_type'].to(self.device)  # (batch,)
        
        error_type_loss = self.error_type_loss(error_type_logits, error_type_labels)
        loss_dict['error_type'] = error_type_loss.item()
        
        # 3. Severity prediction loss
        severity_logits = outputs['severity_logits']  # (batch, num_levels)
        severity_labels = batch['severity'].to(self.device)  # (batch,)
        
        severity_loss = self.severity_loss(severity_logits, severity_labels)
        loss_dict['severity'] = severity_loss.item()
        
        # 4. Confidence loss (should predict 1 if has error, 0 otherwise)
        confidence = outputs['confidence']  # (batch,)
        has_error = batch['has_error'].to(self.device)  # (batch,)
        
        confidence_loss = self.confidence_loss(confidence, has_error)
        loss_dict['confidence'] = confidence_loss.item()
        
        # Combine losses with weights
        total_loss = (
            self.task_weights['error_detection'] * error_det_loss +
            self.task_weights['error_type'] * error_type_loss +
            self.task_weights['severity'] * severity_loss +
            self.task_weights['confidence'] * confidence_loss
        )
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict
    
    def train_epoch(self, train_loader, scheduler=None) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        epoch_losses = defaultdict(list)
        accumulated_loss = 0.0
        
        for step, batch in enumerate(train_loader):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(input_ids, attention_mask)
            
            # Compute loss
            loss, loss_dict = self.compute_loss(outputs, batch)
            
            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps
            accumulated_loss += loss.item()
            
            # Backward pass
            loss.backward()
            
            # Record losses
            for key, value in loss_dict.items():
                epoch_losses[key].append(value)
            
            # Gradient accumulation step
            if (step + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # Optimizer step
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                if scheduler is not None:
                    scheduler.step()
                
                self.global_step += 1
                accumulated_loss = 0.0
        
        # Compute mean losses
        return {key: np.mean(values) for key, values in epoch_losses.items()}
    
    @torch.no_grad()
    def evaluate(self, val_loader) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Evaluate on validation set"""
        self.model.eval()
        
        val_losses = defaultdict(list)
        all_predictions = defaultdict(list)
        all_labels = defaultdict(list)
        
        for batch in val_loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            outputs = self.model(input_ids, attention_mask)
            loss, loss_dict = self.compute_loss(outputs, batch)
            
            for key, value in loss_dict.items():
                val_losses[key].append(value)
            
            # Collect predictions for metrics
            # Error detection
            error_preds = outputs['error_logits'].argmax(dim=-1)
            mask = batch['attention_mask'] == 1
            
            all_predictions['error_detection'].extend(
                error_preds[mask].cpu().numpy().tolist()
            )
            all_labels['error_detection'].extend(
                batch['error_labels'][mask].cpu().numpy().tolist()
            )
            
            # Error type
            all_predictions['error_type'].extend(
                outputs['error_type_logits'].argmax(dim=-1).cpu().numpy().tolist()
            )
            all_labels['error_type'].extend(
                batch['error_type'].cpu().numpy().tolist()
            )
            
            # Severity
            all_predictions['severity'].extend(
                outputs['severity_logits'].argmax(dim=-1).cpu().numpy().tolist()
            )
            all_labels['severity'].extend(
                batch['severity'].cpu().numpy().tolist()
            )
        
        # Compute metrics
        metrics = self._compute_metrics(all_predictions, all_labels)
        mean_losses = {key: np.mean(values) for key, values in val_losses.items()}
        
        return mean_losses, metrics
    
    def _compute_metrics(self, predictions: Dict, labels: Dict) -> Dict[str, float]:
        """Compute evaluation metrics"""
        metrics = {}
        
        # Error detection metrics (per-token)
        error_preds = np.array(predictions['error_detection'])
        error_labels = np.array(labels['error_detection'])
        
        # Accuracy
        metrics['error_accuracy'] = (error_preds == error_labels).mean()
        
        # Precision, Recall, F1 for error class (class 1)
        true_positives = ((error_preds == 1) & (error_labels == 1)).sum()
        false_positives = ((error_preds == 1) & (error_labels == 0)).sum()
        false_negatives = ((error_preds == 0) & (error_labels == 1)).sum()
        
        precision = true_positives / (true_positives + false_positives + 1e-10)
        recall = true_positives / (true_positives + false_negatives + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)
        
        metrics['error_precision'] = precision
        metrics['error_recall'] = recall
        metrics['error_f1'] = f1
        
        # Error type accuracy
        type_preds = np.array(predictions['error_type'])
        type_labels = np.array(labels['error_type'])
        metrics['type_accuracy'] = (type_preds == type_labels).mean()
        
        # Severity accuracy
        sev_preds = np.array(predictions['severity'])
        sev_labels = np.array(labels['severity'])
        metrics['severity_accuracy'] = (sev_preds == sev_labels).mean()
        
        return metrics
    
    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int = 10,
        patience: int = 6,
        save_every: int = 1
    ) -> Dict:
        """
        Full training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum number of epochs
            patience: Early stopping patience
            save_every: Save checkpoint every N epochs
            
        Returns:
            Training history dictionary
        """
        print("\n" + "="*80)
        print("🚀 STARTING TRAINING")
        print("="*80)
        print(f"   Epochs: {num_epochs}")
        print(f"   Learning rate: {self.learning_rate}")
        print(f"   Batch size: {train_loader.batch_size}")
        print(f"   Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"   Effective batch size: {train_loader.batch_size * self.gradient_accumulation_steps}")
        print(f"   Device: {self.device}")
        print("="*80)
        
        # Setup learning rate scheduler
        total_steps = len(train_loader) * num_epochs // self.gradient_accumulation_steps
        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.learning_rate,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        best_f1 = 0.0
        patience_counter = 0
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            print(f"\n📅 Epoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_losses = self.train_epoch(train_loader, scheduler)
            
            # Evaluate
            val_losses, val_metrics = self.evaluate(val_loader)
            
            epoch_time = time.time() - epoch_start
            
            # Log progress
            print(f"   Train Loss: {train_losses['total']:.4f}")
            print(f"   Val Loss: {val_losses['total']:.4f}")
            print(f"   Error F1: {val_metrics['error_f1']:.4f}")
            print(f"   Type Acc: {val_metrics['type_accuracy']:.4f}")
            print(f"   Time: {epoch_time:.1f}s")
            
            # Record history
            self.training_history['train_loss'].append(train_losses['total'])
            self.training_history['val_loss'].append(val_losses['total'])
            self.training_history['error_f1'].append(val_metrics['error_f1'])
            self.training_history['type_accuracy'].append(val_metrics['type_accuracy'])
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pt")
            
            # Check for improvement
            if val_metrics['error_f1'] > best_f1:
                best_f1 = val_metrics['error_f1']
                patience_counter = 0
                self.save_checkpoint("best_model.pt")
                print(f"   ✨ New best model! F1: {best_f1:.4f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping at epoch {epoch + 1}")
                break
        
        # Save final model
        self.save_checkpoint("final_model.pt")
        
        # Save training history
        history_path = os.path.join(self.output_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(dict(self.training_history), f, indent=2)
        
        print("\n" + "="*80)
        print("✅ TRAINING COMPLETE")
        print("="*80)
        print(f"   Best Error F1: {best_f1:.4f}")
        print(f"   Models saved to: {self.output_dir}")
        
        return dict(self.training_history)
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        path = os.path.join(self.output_dir, filename)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'training_history': dict(self.training_history),
            'config': self.model.__class__.__name__
        }
        
        torch.save(checkpoint, path)
        print(f"   💾 Saved checkpoint: {filename}")
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        path = os.path.join(self.output_dir, filename)
        
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.training_history = defaultdict(list, checkpoint['training_history'])
        
        print(f"   📂 Loaded checkpoint: {filename}")


def train_local_llm(
    logs_folder: str,
    output_dir: str = "./models/local_llm",
    config: str = "medium",
    num_epochs: int = 10,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    use_synthetic: bool = True,
    synthetic_samples: int = 2000
):
    """
    Main training function
    
    Args:
        logs_folder: Path to folder containing training logs
        output_dir: Where to save model and checkpoints
        config: Model size ('small', 'medium', 'large')
        num_epochs: Training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        use_synthetic: Also use synthetic training data
        synthetic_samples: Number of synthetic samples to generate
    """
    print("\n" + "="*80)
    print("🧠 LOGSAGE LOCAL LLM TRAINING PIPELINE")
    print("="*80)
    
  # 1. Load existing tokenizer OR create new one
    print("\n📝 Step 1: Loading/Building tokenizer...")
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize training_texts (needed later for dataset)
    training_texts = []
    
    # Collect log files first (needed for both tokenizer and dataset)
    for root, dirs, files in os.walk(logs_folder):
        for file in files:
            if file.endswith(('.log', '.txt')):
                try:
                    with open(os.path.join(root, file), 'r', encoding='utf-8', errors='ignore') as f:
                        training_texts.append(f.read())
                except:
                    continue
    
    print(f"   Found {len(training_texts)} log files")
    
    # Check if tokenizer already exists
    if os.path.exists(tokenizer_path):
        print(f"   ✅ Reusing existing tokenizer from {tokenizer_path}")
        tokenizer = LogTokenizer(vocab_size=16000, min_frequency=2)
        tokenizer.load(tokenizer_path)
        print(f"   ✅ Vocab size: {tokenizer.vocab_size}")
    else:
        print("   🔧 Building new tokenizer...")
        tokenizer = LogTokenizer(vocab_size=16000, min_frequency=2)
        
        if not training_texts:
            print("   ⚠️ No log files found, will train on synthetic data")
            use_synthetic = True
            # Generate synthetic texts for tokenizer training
            print("   Generating synthetic texts for tokenizer...")
            synthetic_texts = []
            error_templates = [
                "ERROR: Module not found: {}\n    at require (module.js:123)\n    at main.js:45",
                "npm ERR! code ERESOLVE\nnpm ERR! ERESOLVE could not resolve\nnpm ERR! peer dep {}@^2.0.0",
                "FAILED tests/test_api.py::test_endpoint\nAssertionError: assert 500 == 200",
                "docker: Error response from daemon: manifest not found: {}:latest",
                "fatal: Could not read from remote repository.\nPlease make sure you have the correct access rights.",
                "TypeError: Cannot read properties of undefined (reading '{}')\n    at Object.<anonymous> (/app/index.js:45:10)",
                "Connection refused: connect ECONNREFUSED 127.0.0.1:5432",
                "FATAL ERROR: JavaScript heap out of memory\n    at node::Abort() [node]",
                "[ERROR] Failed to execute goal org.apache.maven:compile: Compilation failure",
                "PermissionError: [Errno 13] Permission denied: '/etc/config.json'",
            ]
            for i in range(100):
                template = error_templates[i % len(error_templates)]
                synthetic_texts.append(template.format(f"module_{i}"))
            tokenizer.train(synthetic_texts, verbose=True)
        else:
            tokenizer.train(training_texts, verbose=True)
        
        # Save tokenizer
        tokenizer.save(tokenizer_path)
        print(f"   ✅ Tokenizer saved to {tokenizer_path}")
    
    # 2. Build dataset
    print("\n📊 Step 2: Building dataset...")
    builder = LogDatasetBuilder(tokenizer)
    
    samples = []
    
    # From logs folder
    if training_texts:
        folder_samples = builder.build_from_logs_folder(logs_folder, auto_label=True)
        samples.extend(folder_samples)
    
    # Add synthetic data
    if use_synthetic:
        synthetic = builder.create_synthetic_samples(num_samples=synthetic_samples)
        samples.extend(synthetic)
    
    print(f"   Total samples: {len(samples)}")
    
    # Split into train/val
    np.random.shuffle(samples)
    split_idx = int(len(samples) * 0.9)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]
    
    print(f"   Train: {len(train_samples)}, Val: {len(val_samples)}")
    
    # 3. Create model
    print("\n🔧 Step 3: Creating model...")
    
    if config == "small":
        model_config = LogErrorDetectorConfig.small()
    elif config == "large":
        model_config = LogErrorDetectorConfig.large()
    else:
        model_config = LogErrorDetectorConfig.medium()
    
    # Update vocab size to match tokenizer
    model_config.vocab_size = len(tokenizer.token_to_id)
    model_config.pad_token_id = tokenizer.pad_token_id
    
    model = LogErrorDetectorLLM(**model_config.to_dict())
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   Model parameters: {num_params:,}")
    
    # Save config
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(model_config.to_dict(), f, indent=2)
    
    # 4. Create data loaders
    print("\n📦 Step 4: Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        train_samples,
        val_samples,
        tokenizer,
        batch_size=batch_size,
        max_length=1024
    )
    
    # 5. Train
    print("\n🎯 Step 5: Training...")
    trainer = LogLLMTrainer(
        model=model,
        tokenizer=tokenizer,
        output_dir=output_dir,
        learning_rate=learning_rate,
        gradient_accumulation_steps=4
    )
    
    history = trainer.train(
        train_loader,
        val_loader,
        num_epochs=num_epochs,
        patience=3
    )
    
    return model, tokenizer, history


# Main entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train LogSage Local LLM")
    parser.add_argument("--logs_folder", type=str, default="./training_data/logs",
                       help="Path to training logs folder")
    parser.add_argument("--output_dir", type=str, default="./models/local_llm",
                       help="Output directory for model")
    parser.add_argument("--config", type=str, default="medium",
                       choices=["small", "medium", "large"],
                       help="Model size configuration")
    parser.add_argument("--epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--synthetic", action="store_true",
                       help="Include synthetic training data")
    parser.add_argument("--synthetic_samples", type=int, default=2000,
                       help="Number of synthetic samples")
    
    args = parser.parse_args()
    
    train_local_llm(
        logs_folder=args.logs_folder,
        output_dir=args.output_dir,
        config=args.config,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_synthetic=args.synthetic,
        synthetic_samples=args.synthetic_samples
    )
