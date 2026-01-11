"""
LogSage Local LLM - Custom Transformer Model Architecture
Built from scratch for CI/CD log error detection

This is Stage 1 of the two-stage analysis pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict, List


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_seq_length: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        position = torch.arange(max_seq_length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_seq_length, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but should be saved)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_length, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism built from scratch"""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query, key, value: Tensors of shape (batch_size, seq_length, d_model)
            mask: Optional attention mask
        Returns:
            output: Tensor of shape (batch_size, seq_length, d_model)
            attention_weights: Tensor of shape (batch_size, num_heads, seq_length, seq_length)
        """
        batch_size = query.size(0)
        
        # Linear projections and reshape for multi-head
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape and project output
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)
        
        return output, attention_weights


class FeedForward(nn.Module):
    """Position-wise feed-forward network"""
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()  # GELU activation (used in modern transformers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer"""
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self-attention with residual connection and layer norm
        attn_output, attn_weights = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # Feed-forward with residual connection and layer norm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        
        return x, attn_weights


class LogErrorDetectorLLM(nn.Module):
    """
    Custom Transformer-based LLM for CI/CD Log Error Detection
    
    This model is designed specifically for:
    1. Error line detection (binary classification per line)
    2. Error type classification (multi-class)
    3. Error severity prediction
    4. Root cause token identification
    
    Architecture:
    - Embedding layer for log tokens
    - Positional encoding
    - N transformer encoder layers
    - Task-specific heads for different outputs
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 1024,
        max_seq_length: int = 2048,
        num_error_types: int = 10,
        num_severity_levels: int = 4,
        dropout: float = 0.1,
        pad_token_id: int = 0
    ):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        
        # Transformer encoder layers
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)
        
        # ============ Task-Specific Heads ============
        
        # Head 1: Error line detection (per-token binary classification)
        # Predicts whether each token is part of an error
        self.error_detection_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)  # Binary: error or not
        )
        
        # Head 2: Error type classification (sequence-level)
        # Uses [CLS] token representation
        self.error_type_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_error_types)
        )
        
        # Head 3: Severity prediction (sequence-level)
        self.severity_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, num_severity_levels)
        )
        
        # Head 4: Confidence score (sequence-level)
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()
        )
        
        # Error type labels
        self.error_types = [
            'unit_test_failure',
            'compilation_error',
            'dependency_error',
            'permission_error',
            'network_error',
            'timeout_error',
            'memory_error',
            'configuration_error',
            'docker_error',
            'unknown_error'
        ]
        
        self.severity_levels = ['info', 'warning', 'error', 'critical']
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier/Glorot initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])
    
    def create_padding_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Create attention mask for padding tokens"""
        # Shape: (batch_size, 1, 1, seq_length) for broadcasting
        
        mask = (input_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2)
        return mask.float()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_length)
            attention_mask: Optional mask of shape (batch_size, seq_length)
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing:
            - error_logits: Per-token error detection logits
            - error_type_logits: Error type classification logits
            - severity_logits: Severity level logits
            - confidence: Confidence score (0-1)
            - attention_weights: (optional) List of attention weights per layer
        """
        batch_size, seq_length = input_ids.shape
        input_ids = torch.clamp(input_ids, 0, self.vocab_size - 1)
        
        # Create padding mask if not provided
        if attention_mask is None:
            mask = self.create_padding_mask(input_ids)
        else:
            mask = attention_mask.unsqueeze(1).unsqueeze(2).float()
        
        # Embed tokens
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Pass through transformer encoder layers
        attention_weights_list = []
        for encoder_layer in self.encoder_layers:
            x, attn_weights = encoder_layer(x, mask)
            if return_attention:
                attention_weights_list.append(attn_weights)
        
        # Final layer norm
        x = self.final_norm(x)
        
        
        
        # Per-token error detection
        error_logits = self.error_detection_head(x)  # (batch, seq, 2)
        
        # Use first token ([CLS] equivalent) for sequence-level tasks
        cls_representation = x[:, 0, :]  # (batch, d_model)
        
        # Also compute pooled representation (mean of non-padding tokens)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = x.mean(dim=1)
        
        # Combine CLS and pooled for better representation
        combined = (cls_representation + pooled) / 2
        
        # Error type classification
        error_type_logits = self.error_type_head(combined)  # (batch, num_error_types)
        
        # Severity prediction
        severity_logits = self.severity_head(combined)  # (batch, num_severity_levels)
        
        # Confidence score
        confidence = self.confidence_head(combined)  # (batch, 1)
        
        outputs = {
            'error_logits': error_logits,
            'error_type_logits': error_type_logits,
            'severity_logits': severity_logits,
            'confidence': confidence.squeeze(-1),
            'hidden_states': x
        }
        
        if return_attention:
            outputs['attention_weights'] = attention_weights_list
        
        return outputs
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        threshold: float = 0.5
    ) -> Dict[str, any]:
        """
        Make predictions with the model
        
        Returns human-readable predictions
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            
            # Error detection per token
            error_probs = F.softmax(outputs['error_logits'], dim=-1)
            error_predictions = (error_probs[:, :, 1] > threshold).long()
            
            # Error type
            error_type_probs = F.softmax(outputs['error_type_logits'], dim=-1)
            error_type_idx = error_type_probs.argmax(dim=-1)
            
            # Severity
            severity_probs = F.softmax(outputs['severity_logits'], dim=-1)
            severity_idx = severity_probs.argmax(dim=-1)
            
            # Confidence
            confidence = outputs['confidence']
            
            predictions = {
                'error_tokens': error_predictions,
                'error_token_probs': error_probs[:, :, 1],
                'error_type': [self.error_types[idx] for idx in error_type_idx.tolist()],
                'error_type_probs': error_type_probs,
                'severity': [self.severity_levels[idx] for idx in severity_idx.tolist()],
                'severity_probs': severity_probs,
                'confidence': confidence
            }
            
            return predictions
    
    def get_error_lines(
        self,
        input_ids: torch.Tensor,
        line_boundaries: List[Tuple[int, int]],
        attention_mask: Optional[torch.Tensor] = None,
        threshold: float = 0.5
    ) -> List[Dict]:
        """
        Get error line predictions with line-level aggregation
        
        Args:
            input_ids: Token IDs
            line_boundaries: List of (start_idx, end_idx) for each line
            attention_mask: Optional attention mask
            threshold: Confidence threshold for error detection
            
        Returns:
            List of dictionaries with error line information
        """
        predictions = self.predict(input_ids, attention_mask, threshold)
        
        error_lines = []
        for batch_idx in range(input_ids.size(0)):
            batch_errors = []
            
            for line_idx, (start, end) in enumerate(line_boundaries):
                if start >= input_ids.size(1):
                    break
                    
                end = min(end, input_ids.size(1))
                
                # Get error probability for this line (max of token probabilities)
                line_error_prob = predictions['error_token_probs'][batch_idx, start:end].max().item()
                
                if line_error_prob > threshold:
                    batch_errors.append({
                        'line_index': line_idx,
                        'start_token': start,
                        'end_token': end,
                        'error_probability': line_error_prob,
                        'error_type': predictions['error_type'][batch_idx],
                        'severity': predictions['severity'][batch_idx]
                    })
            
            error_lines.append(batch_errors)
        
        return error_lines


class LogErrorDetectorConfig:
    """Configuration class for LogErrorDetectorLLM"""
    
    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 1024,
        max_seq_length: int = 2048,
        num_error_types: int = 10,
        num_severity_levels: int = 4,
        dropout: float = 0.1,
        pad_token_id: int = 0
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.max_seq_length = max_seq_length
        self.num_error_types = num_error_types
        self.num_severity_levels = num_severity_levels
        self.dropout = dropout
        self.pad_token_id = pad_token_id
    
    def to_dict(self) -> Dict:
        return self.__dict__
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'LogErrorDetectorConfig':
        return cls(**config_dict)
    
    @classmethod
    def small(cls) -> 'LogErrorDetectorConfig':
        """Small model configuration (~10M parameters)"""
        return cls(
            vocab_size=16000,
            d_model=128,
            num_heads=4,
            num_layers=4,
            d_ff=512,
            max_seq_length=1024,
            dropout=0.1
        )
    
    @classmethod
    def medium(cls) -> 'LogErrorDetectorConfig':
        """Medium model configuration (~50M parameters)"""
        return cls(
            vocab_size=32000,
            d_model=256,
            num_heads=8,
            num_layers=6,
            d_ff=1024,
            max_seq_length=2048,
            dropout=0.1
        )
    
    @classmethod
    def large(cls) -> 'LogErrorDetectorConfig':
        """Large model configuration (~150M parameters)"""
        return cls(
            vocab_size=50000,
            d_model=512,
            num_heads=8,
            num_layers=8,
            d_ff=2048,
            max_seq_length=4096,
            dropout=0.1
        )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Quick test
if __name__ == "__main__":
    print("Testing LogErrorDetectorLLM...")
    
    # Create model with medium config
    config = LogErrorDetectorConfig.medium()
    model = LogErrorDetectorLLM(**config.to_dict())
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Test forward pass
    batch_size = 2
    seq_length = 512
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    
    outputs = model(input_ids, attention_mask)
    
    print(f"Error logits shape: {outputs['error_logits'].shape}")
    print(f"Error type logits shape: {outputs['error_type_logits'].shape}")
    print(f"Severity logits shape: {outputs['severity_logits'].shape}")
    print(f"Confidence shape: {outputs['confidence'].shape}")
    
    # Test prediction
    predictions = model.predict(input_ids, attention_mask)
    print(f"\nPredicted error type: {predictions['error_type']}")
    print(f"Predicted severity: {predictions['severity']}")
    print(f"Confidence: {predictions['confidence']}")
    
    print("\n✅ Model test passed!")
