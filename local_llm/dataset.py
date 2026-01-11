"""
LogSage Dataset Classes for Training Local LLM

Handles:
- Loading and preprocessing CI/CD log data
- Creating training examples with labels
- Data augmentation for log data
"""

import os
import json
import random
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import re
from collections import defaultdict


class LogErrorDataset(Dataset):
    """
    PyTorch Dataset for CI/CD log error detection training
    
    Each sample contains:
    - input_ids: Tokenized log content
    - attention_mask: Mask for padding
    - error_labels: Per-token binary labels (0=normal, 1=error)
    - error_type: Error type classification label
    - severity: Severity level label
    - line_boundaries: Token positions for each line
    """
    
    ERROR_TYPES = [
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
    
    SEVERITY_LEVELS = ['info', 'warning', 'error', 'critical']
    
    def __init__(
        self,
        data: List[Dict],
        tokenizer,
        max_length: int = 2048,
        augment: bool = False
    ):
        """
        Args:
            data: List of labeled log samples
            tokenizer: LogTokenizer instance
            max_length: Maximum sequence length
            augment: Apply data augmentation
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        
        self.error_type_to_id = {t: i for i, t in enumerate(self.ERROR_TYPES)}
        self.severity_to_id = {s: i for i, s in enumerate(self.SEVERITY_LEVELS)}
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]
        
        # Get log content
        log_content = sample['log_content']
        
        # Apply augmentation if enabled
        if self.augment:
            log_content = self._augment_log(log_content)
        
        # Tokenize with line information
        encoded = self.tokenizer.encode_log_with_line_info(
            log_content, 
            max_length=self.max_length
        )
        
        # Get error labels
        error_labels = self._create_error_labels(
            encoded['line_boundaries'],
            sample.get('error_lines', []),
            len(encoded['input_ids'])
        )
        
        # Get error type
        error_type = sample.get('error_type', 'unknown_error')
        error_type_id = self.error_type_to_id.get(error_type, 9)  # 9 = unknown
        
        # Get severity
        severity = sample.get('severity', 'error')
        severity_id = self.severity_to_id.get(severity, 2)  # 2 = error
        
        # Clamp input_ids to valid range (vocab_size - 1)
        vocab_size = self.tokenizer.vocab_size if hasattr(self.tokenizer, 'vocab_size') else 16000
        input_ids = [min(max(0, tid), vocab_size - 1) for tid in encoded['input_ids']]


        return {
            'input_ids': torch.tensor(encoded['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(encoded['attention_mask'], dtype=torch.long),
            'error_labels': torch.tensor(error_labels, dtype=torch.long),
            'error_type': torch.tensor(error_type_id, dtype=torch.long),
            'severity': torch.tensor(severity_id, dtype=torch.long),
            'has_error': torch.tensor(1 if sample.get('error_lines') else 0, dtype=torch.float)
        }
    
    def _create_error_labels(
        self,
        line_boundaries: List[Dict],
        error_lines: List[int],
        seq_length: int
    ) -> List[int]:
        """Create per-token error labels"""
        labels = [0] * seq_length
        
        error_line_set = set(error_lines)
        
        for boundary in line_boundaries:
            if boundary['line_index'] in error_line_set:
                
                for i in range(boundary['start_token'], boundary['end_token']):
                    if i < seq_length:
                        labels[i] = 1
        
        return labels
    
    def _augment_log(self, log_content: str) -> str:
        """Apply data augmentation to log content"""
        lines = log_content.split('\n')
        
        
        if random.random() < 0.3:
            
            lines = self._shuffle_non_critical_lines(lines)
        
        if random.random() < 0.2:
           
            lines = self._add_noise_lines(lines)
        
        if random.random() < 0.3:
          
            lines = [self._modify_timestamp(line) for line in lines]
        
        return '\n'.join(lines)
    
    def _shuffle_non_critical_lines(self, lines: List[str]) -> List[str]:
        """Shuffle non-critical lines while preserving error context"""
        error_keywords = ['error', 'fail', 'exception', 'fatal', 'traceback']
        
        critical_indices = set()
        for i, line in enumerate(lines):
            if any(kw in line.lower() for kw in error_keywords):
                # Mark this line and surrounding lines as critical
                for j in range(max(0, i-2), min(len(lines), i+3)):
                    critical_indices.add(j)
        
        # Separate critical and non-critical
        non_critical = [(i, line) for i, line in enumerate(lines) if i not in critical_indices]
        
        if len(non_critical) > 3:
            # Shuffle a subset
            random.shuffle(non_critical)
        
        # Reconstruct
        result = list(lines)
        for new_idx, (orig_idx, line) in enumerate(non_critical):
            if new_idx < len(non_critical):
                result[non_critical[new_idx][0]] = line
        
        return result
    
    def _add_noise_lines(self, lines: List[str]) -> List[str]:
        """Add random noise lines to simulate verbose logging"""
        noise_templates = [
            "[INFO] Processing request...",
            "[DEBUG] Cache hit for key: {}",
            "[INFO] Connection established",
            "[DEBUG] Memory usage: {} MB",
            "[INFO] Step completed successfully",
            "[DEBUG] Entering function: {}",
        ]
        
        result = []
        for line in lines:
            result.append(line)
            if random.random() < 0.1:
                noise = random.choice(noise_templates).format(random.randint(1, 1000))
                result.append(noise)
        
        return result
    
    def _modify_timestamp(self, line: str) -> str:
        """Modify timestamps to create variation"""
        # Replace timestamp patterns with slightly modified versions
        pattern = r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}'
        
        def replace_ts(match):
            # Just change the time slightly
            ts = match.group()
            parts = list(ts)
            if len(parts) > 15:
                # Modify seconds
                parts[-1] = str(random.randint(0, 9))
            return ''.join(parts)
        
        return re.sub(pattern, replace_ts, line)


class LogDatasetBuilder:
    """
    Builds training datasets from raw log files and annotations
    """
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        
        # Patterns for automatic labeling
        self.error_patterns = [
            (r'\b(error|ERROR)\b', 'error'),
            (r'\b(fatal|FATAL)\b', 'critical'),
            (r'\b(fail|FAIL|failed|FAILED)\b', 'error'),
            (r'\b(exception|Exception|EXCEPTION)\b', 'error'),
            (r'\b(panic|PANIC)\b', 'critical'),
            (r'\b(warn|WARN|warning|WARNING)\b', 'warning'),
            (r'Traceback \(most recent call last\)', 'error'),
            (r'^\s+at\s+[\w.]+\(', 'error'),  # Stack trace
        ]
        
        self.error_type_patterns = {
            'unit_test_failure': [r'test.*fail', r'assert', r'pytest', r'jest', r'FAILED.*test'],
            'compilation_error': [r'compile.*error', r'syntax error', r'cannot find symbol', r'undefined reference'],
            'dependency_error': [r'module not found', r'no such file', r'ENOENT', r'cannot resolve', r'missing dependency'],
            'permission_error': [r'permission denied', r'access denied', r'EACCES', r'unauthorized'],
            'network_error': [r'connection refused', r'timeout', r'ETIMEDOUT', r'network unreachable'],
            'timeout_error': [r'timeout', r'timed out', r'deadline exceeded'],
            'memory_error': [r'out of memory', r'OOM', r'memory allocation', r'heap'],
            'configuration_error': [r'config.*error', r'invalid config', r'missing.*env', r'environment variable'],
            'docker_error': [r'docker.*error', r'container.*fail', r'image not found', r'dockerfile'],
        }
    
    def build_from_logs_folder(
        self,
        folder_path: str,
        output_path: Optional[str] = None,
        auto_label: bool = True
    ) -> List[Dict]:
        """
        Build dataset from folder of log files
        
        Args:
            folder_path: Path to folder containing .log files
            output_path: Optional path to save processed dataset
            auto_label: Automatically label errors using patterns
            
        Returns:
            List of processed samples
        """
        print(f"📂 Building dataset from: {folder_path}")
        
        samples = []
        log_files = []
        
        # Find all log files
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.endswith(('.log', '.txt')):
                    log_files.append(os.path.join(root, file))
        
        print(f"   Found {len(log_files)} log files")
        
        for file_path in log_files:
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                
                if auto_label:
                    sample = self._auto_label_log(content, file_path)
                else:
                    sample = {
                        'log_content': content,
                        'source_file': file_path,
                        'error_lines': [],
                        'error_type': 'unknown_error',
                        'severity': 'error'
                    }
                
                samples.append(sample)
                
            except Exception as e:
                print(f"   ⚠️ Error processing {file_path}: {e}")
        
        print(f"   ✅ Processed {len(samples)} samples")
        
        # Save if output path provided
        if output_path:
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(samples, f, indent=2)
            print(f"   💾 Saved to {output_path}")
        
        return samples
    
    def _auto_label_log(self, content: str, source_file: str) -> Dict:
        """Automatically label a log file"""
        lines = content.split('\n')
        
        error_lines = []
        max_severity = 'info'
        severity_priority = {'info': 0, 'warning': 1, 'error': 2, 'critical': 3}
        
        # Find error lines
        for i, line in enumerate(lines):
            for pattern, severity in self.error_patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    error_lines.append(i)
                    if severity_priority[severity] > severity_priority[max_severity]:
                        max_severity = severity
                    break
        
        # Expand context around errors (include surrounding lines)
        expanded_errors = set()
        for line_idx in error_lines:
            for j in range(max(0, line_idx - 2), min(len(lines), line_idx + 5)):
                expanded_errors.add(j)
        
        # Detect error type
        error_type = self._detect_error_type(content)
        
        return {
            'log_content': content,
            'source_file': source_file,
            'error_lines': sorted(list(expanded_errors)),
            'error_type': error_type,
            'severity': max_severity,
            'num_raw_errors': len(error_lines)
        }
    
    def _detect_error_type(self, content: str) -> str:
        """Detect the type of error from log content"""
        content_lower = content.lower()
        
        type_scores = defaultdict(int)
        
        for error_type, patterns in self.error_type_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, content_lower)
                type_scores[error_type] += len(matches) * 2
        
        if type_scores:
            return max(type_scores, key=type_scores.get)
        
        return 'unknown_error'
    
    def build_from_annotations(
        self,
        annotations_file: str,
        logs_folder: str
    ) -> List[Dict]:
        """
        Build dataset from manual annotations file
        
        Annotations file format (JSON):
        [
            {
                "file": "path/to/log.log",
                "error_lines": [10, 11, 12, 45, 46],
                "error_type": "unit_test_failure",
                "severity": "error",
                "root_cause": "Test assertion failed"
            },
            ...
        ]
        """
        print(f"📂 Building dataset from annotations: {annotations_file}")
        
        with open(annotations_file, 'r') as f:
            annotations = json.load(f)
        
        samples = []
        
        for ann in annotations:
            log_path = os.path.join(logs_folder, ann['file'])
            
            if not os.path.exists(log_path):
                print(f"   ⚠️ Log file not found: {log_path}")
                continue
            
            with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            sample = {
                'log_content': content,
                'source_file': log_path,
                'error_lines': ann.get('error_lines', []),
                'error_type': ann.get('error_type', 'unknown_error'),
                'severity': ann.get('severity', 'error'),
                'root_cause': ann.get('root_cause', '')
            }
            
            samples.append(sample)
        
        print(f"   ✅ Loaded {len(samples)} annotated samples")
        return samples
    
    def create_synthetic_samples(self, num_samples: int = 1000) -> List[Dict]:
        """
        Create synthetic training samples for bootstrapping
        
        Generates various error patterns programmatically
        """
        print(f"🔧 Generating {num_samples} synthetic samples...")
        
        samples = []
        templates = self._get_error_templates()
        
        for i in range(num_samples):
            # Pick random template
            template = random.choice(templates)
            
            # Generate log content
            content, error_lines = self._generate_from_template(template)
            
            samples.append({
                'log_content': content,
                'source_file': f'synthetic_{i}.log',
                'error_lines': error_lines,
                'error_type': template['error_type'],
                'severity': template['severity']
            })
        
        print(f"   ✅ Generated {len(samples)} synthetic samples")
        return samples
    
    def _get_error_templates(self) -> List[Dict]:
        """Get templates for synthetic data generation"""
        return [
            {
                'error_type': 'unit_test_failure',
                'severity': 'error',
                'prefix_lines': [
                    "Running test suite...",
                    "Test: {test_name}",
                    "[INFO] Setting up test environment"
                ],
                'error_lines': [
                    "FAILED {test_name}",
                    "AssertionError: {assertion}",
                    "Expected: {expected}",
                    "Actual: {actual}"
                ],
                'suffix_lines': [
                    "1 failed, 23 passed in 5.2s"
                ]
            },
            {
                'error_type': 'dependency_error',
                'severity': 'error',
                'prefix_lines': [
                    "Installing dependencies...",
                    "npm install",
                ],
                'error_lines': [
                    "npm ERR! code ENOENT",
                    "npm ERR! syscall open",
                    "npm ERR! path {path}",
                    "npm ERR! enoent ENOENT: no such file or directory"
                ],
                'suffix_lines': [
                    "npm ERR! Complete log available at: /root/.npm/_logs/"
                ]
            },
            {
                'error_type': 'compilation_error',
                'severity': 'error',
                'prefix_lines': [
                    "Compiling source files...",
                    "javac -d build src/*.java"
                ],
                'error_lines': [
                    "error: cannot find symbol",
                    "  symbol:   class {class_name}",
                    "  location: class {location}",
                    "{file}:{line}: error: {message}"
                ],
                'suffix_lines': [
                    "1 error",
                    "BUILD FAILED"
                ]
            },
            {
                'error_type': 'network_error',
                'severity': 'error',
                'prefix_lines': [
                    "Connecting to server...",
                    "HTTP GET {url}"
                ],
                'error_lines': [
                    "Error: connect ECONNREFUSED {ip}:{port}",
                    "    at TCPConnectWrap.afterConnect",
                    "Connection timeout after 30000ms"
                ],
                'suffix_lines': [
                    "Retry attempt 3/3 failed"
                ]
            },
            {
                'error_type': 'docker_error',
                'severity': 'critical',
                'prefix_lines': [
                    "Building Docker image...",
                    "Step 1/10 : FROM node:16"
                ],
                'error_lines': [
                    "ERROR: failed to solve: {image}",
                    "error during connect: connection refused",
                    "Cannot connect to Docker daemon"
                ],
                'suffix_lines': [
                    "Build failed"
                ]
            }
        ]
    
    def _generate_from_template(self, template: Dict) -> Tuple[str, List[int]]:
        """Generate log content from template"""
        lines = []
        error_line_indices = []
        
        # Variables for templating
        vars = {
            'test_name': f'test_{random.choice(["login", "signup", "api", "db", "auth"])}_{random.randint(1, 100)}',
            'assertion': random.choice(['assert True == False', 'assertEqual(a, b)', 'assertNotNone(result)']),
            'expected': str(random.randint(100, 999)),
            'actual': str(random.randint(100, 999)),
            'path': f'/app/{random.choice(["package.json", "requirements.txt", "Cargo.toml"])}',
            'class_name': random.choice(['UserService', 'DatabaseConnection', 'ApiHandler']),
            'location': random.choice(['Main.java', 'App.java', 'Service.java']),
            'file': f'src/{random.choice(["main", "app", "service"])}.java',
            'line': str(random.randint(10, 500)),
            'message': random.choice(['method not found', 'type mismatch', 'incompatible types']),
            'url': f'https://api.example.com/{random.choice(["users", "data", "health"])}',
            'ip': f'{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,255)}',
            'port': str(random.choice([3000, 5432, 6379, 8080, 27017])),
            'image': f'node:{random.choice(["14", "16", "18"])}-alpine'
        }
        
        # Add prefix lines
        for line_template in template['prefix_lines']:
            lines.append(line_template.format(**vars))
        
        # Add some random info lines
        for _ in range(random.randint(2, 5)):
            lines.append(f"[INFO] Step {random.randint(1, 10)} completed")
        
        # Add error lines
        error_start = len(lines)
        for line_template in template['error_lines']:
            lines.append(line_template.format(**vars))
        error_end = len(lines)
        
        # Record error line indices
        error_line_indices = list(range(error_start, error_end))
        
        # Add suffix lines
        for line_template in template['suffix_lines']:
            lines.append(line_template.format(**vars))
        
        return '\n'.join(lines), error_line_indices


def create_data_loaders(
    train_data: List[Dict],
    val_data: List[Dict],
    tokenizer,
    batch_size: int = 16,
    max_length: int = 2048
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders
    """
    train_dataset = LogErrorDataset(
        data=train_data,
        tokenizer=tokenizer,
        max_length=max_length,
        augment=True
    )
    
    val_dataset = LogErrorDataset(
        data=val_data,
        tokenizer=tokenizer,
        max_length=max_length,
        augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader


# Test
if __name__ == "__main__":
    from tokenizer_utils import LogTokenizer
    
    print("Testing LogErrorDataset...")
    
    # Create tokenizer
    tokenizer = LogTokenizer(vocab_size=5000, min_frequency=1)
    tokenizer.train([
        "ERROR: test failed",
        "npm install completed",
        "FATAL: connection refused"
    ])
    
    # Create sample data
    sample_data = [
        {
            'log_content': """[INFO] Starting test
ERROR: Connection refused
    at connect(db.js:45)
Test failed""",
            'error_lines': [1, 2],
            'error_type': 'network_error',
            'severity': 'error'
        }
    ]
    
    # Create dataset
    dataset = LogErrorDataset(sample_data, tokenizer, max_length=256)
    
    # Get sample
    sample = dataset[0]
    print(f"Input IDs shape: {sample['input_ids'].shape}")
    print(f"Error labels shape: {sample['error_labels'].shape}")
    print(f"Error type: {sample['error_type']}")
    print(f"Severity: {sample['severity']}")
    
    # Test dataset builder
    builder = LogDatasetBuilder(tokenizer)
    synthetic = builder.create_synthetic_samples(num_samples=5)
    print(f"\nGenerated {len(synthetic)} synthetic samples")
    print(f"Sample error type: {synthetic[0]['error_type']}")
    
    print("\n✅ Dataset test passed!")
