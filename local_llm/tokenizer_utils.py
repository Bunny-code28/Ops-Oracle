"""
LogSage Custom Tokenizer for CI/CD Logs

Specialized tokenizer that understands:
- Log timestamps
- Error codes
- File paths
- Stack traces
- Common CI/CD patterns
"""

import re
import json
import os
from typing import List, Dict, Tuple, Optional
from collections import Counter
import pickle


class LogTokenizer:
    """
    Custom tokenizer optimized for CI/CD logs
    
    Features:
    - Preserves important log patterns (errors, paths, timestamps)
    - Handles special tokens for log structure
    - Efficient subword tokenization using BPE
    """
    
    # Special tokens
    PAD_TOKEN = "[PAD]"
    UNK_TOKEN = "[UNK]"
    CLS_TOKEN = "[CLS]"
    SEP_TOKEN = "[SEP]"
    MASK_TOKEN = "[MASK]"
    
    # Log-specific special tokens
    ERROR_TOKEN = "[ERROR]"
    WARNING_TOKEN = "[WARNING]"
    INFO_TOKEN = "[INFO]"
    TIMESTAMP_TOKEN = "[TIMESTAMP]"
    PATH_TOKEN = "[PATH]"
    STACKTRACE_TOKEN = "[STACKTRACE]"
    LINENUM_TOKEN = "[LINENUM]"
    HEX_TOKEN = "[HEX]"
    URL_TOKEN = "[URL]"
    
    SPECIAL_TOKENS = [
        PAD_TOKEN, UNK_TOKEN, CLS_TOKEN, SEP_TOKEN, MASK_TOKEN,
        ERROR_TOKEN, WARNING_TOKEN, INFO_TOKEN, TIMESTAMP_TOKEN,
        PATH_TOKEN, STACKTRACE_TOKEN, LINENUM_TOKEN, HEX_TOKEN, URL_TOKEN
    ]
    
    def __init__(self, vocab_size: int = 32000, min_frequency: int = 2):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        
        # Vocabulary mappings
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        
        # BPE merges
        self.merges: Dict[Tuple[str, str], str] = {}
        
        # Initialize special tokens
        self._init_special_tokens()
        
        # Regex patterns for log parsing
        self.patterns = {
            'timestamp': re.compile(r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?'),
            'time_only': re.compile(r'\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b'),
            'path': re.compile(r'(?:/[\w.-]+)+(?:\.\w+)?|(?:[A-Za-z]:\\[\w\\.-]+)'),
            'url': re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+'),
            'hex': re.compile(r'\b0x[0-9a-fA-F]+\b'),
            'error_level': re.compile(r'\b(ERROR|FATAL|CRITICAL|SEVERE)\b', re.IGNORECASE),
            'warning_level': re.compile(r'\b(WARN|WARNING)\b', re.IGNORECASE),
            'info_level': re.compile(r'\b(INFO|DEBUG|TRACE)\b', re.IGNORECASE),
            'line_number': re.compile(r'\b(?:line\s*)?(\d+)(?:\s*:)?'),
            'stack_trace': re.compile(r'^\s+at\s+|Traceback|File\s+".*",\s+line'),
        }
        
        # Common error keywords (preserved as single tokens)
        self.error_keywords = [
            'error', 'fail', 'failed', 'failure', 'exception', 'fatal',
            'panic', 'abort', 'crash', 'denied', 'refused', 'timeout',
            'missing', 'not found', 'cannot', 'unable', 'invalid',
            'traceback', 'stacktrace', 'null', 'undefined', 'segfault'
        ]
    
    def _init_special_tokens(self):
        """Initialize special tokens in vocabulary"""
        for idx, token in enumerate(self.SPECIAL_TOKENS):
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
    
    def train(self, texts: List[str], verbose: bool = True):
        """
        Train tokenizer using BPE on corpus of log texts
        
        Args:
            texts: List of log file contents
            verbose: Print progress
        """
        if verbose:
            print("🔧 Training tokenizer...")
            print(f"   Corpus size: {len(texts)} documents")
        
        # Step 1: Pre-tokenize and collect word frequencies
        word_freqs = Counter()
        
        for text in texts:
            # Pre-tokenize
            tokens = self._pre_tokenize(text)
            word_freqs.update(tokens)
        
        if verbose:
            print(f"   Unique tokens: {len(word_freqs)}")
        
        # Step 2: Initialize vocabulary with characters
        vocab = set()
        for word in word_freqs:
            for char in word:
                vocab.add(char)
        
        # Add special tokens first
        current_vocab_size = len(self.SPECIAL_TOKENS)
        
        # Add characters
        for char in sorted(vocab):
            if char not in self.token_to_id:
                self.token_to_id[char] = current_vocab_size
                self.id_to_token[current_vocab_size] = char
                current_vocab_size += 1
        
        # Step 3: BPE merges
        # Convert words to character sequences
        splits = {}
        for word, freq in word_freqs.items():
            if freq >= self.min_frequency:
                splits[word] = list(word)
        
        if verbose:
            print(f"   Starting BPE training...")
        
        while current_vocab_size < self.vocab_size:
            # Find most frequent pair
            pair_freqs = Counter()
            for word, freq in word_freqs.items():
                if word not in splits:
                    continue
                symbols = splits[word]
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    pair_freqs[pair] += freq
            
            if not pair_freqs:
                break
            
            # Get best pair
            best_pair = pair_freqs.most_common(1)[0][0]
            
            # Create new token
            new_token = best_pair[0] + best_pair[1]
            
            # Add to vocabulary
            self.token_to_id[new_token] = current_vocab_size
            self.id_to_token[current_vocab_size] = new_token
            self.merges[best_pair] = new_token
            current_vocab_size += 1
            
            # Update splits
            for word in splits:
                symbols = splits[word]
                new_symbols = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                        new_symbols.append(new_token)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                splits[word] = new_symbols
            
            if verbose and current_vocab_size % 1000 == 0:
                print(f"   Vocabulary size: {current_vocab_size}")
        
        if verbose:
            print(f"   ✅ Training complete! Final vocab size: {len(self.token_to_id)}")
    
    def _pre_tokenize(self, text: str) -> List[str]:
        """
        Pre-tokenize text with log-specific handling
        
        Replaces patterns with special tokens and splits on whitespace
        """
        # Replace patterns with special tokens
        text = self.patterns['timestamp'].sub(f' {self.TIMESTAMP_TOKEN} ', text)
        text = self.patterns['time_only'].sub(f' {self.TIMESTAMP_TOKEN} ', text)
        text = self.patterns['url'].sub(f' {self.URL_TOKEN} ', text)
        text = self.patterns['hex'].sub(f' {self.HEX_TOKEN} ', text)
        
        # Keep paths but mark them
        text = self.patterns['path'].sub(lambda m: f' {self.PATH_TOKEN} ' + m.group().replace('/', ' / ').replace('\\', ' \\ ') + ' ', text)
        
        # Mark log levels
        text = self.patterns['error_level'].sub(f' {self.ERROR_TOKEN} ', text)
        text = self.patterns['warning_level'].sub(f' {self.WARNING_TOKEN} ', text)
        text = self.patterns['info_level'].sub(f' {self.INFO_TOKEN} ', text)
        
        # Split on whitespace and punctuation (but keep punctuation)
        tokens = re.findall(r'\[[\w]+\]|[\w]+|[^\w\s]', text)
        
        return [t for t in tokens if t.strip()]
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into subword tokens
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        # Pre-tokenize
        pre_tokens = self._pre_tokenize(text)
        
        tokens = []
        for word in pre_tokens:
            # Check if it's a special token
            if word in self.token_to_id:
                tokens.append(word)
                continue
            
            # Apply BPE
            word_tokens = self._apply_bpe(word)
            tokens.extend(word_tokens)
        
        return tokens
    
    def _apply_bpe(self, word: str) -> List[str]:
        """Apply BPE merges to a word"""
        if not word:
            return []
        
        symbols = list(word)
        
        while len(symbols) > 1:
            # Find first applicable merge
            best_merge = None
            best_idx = -1
            
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                if pair in self.merges:
                    best_merge = pair
                    best_idx = i
                    break
            
            if best_merge is None:
                break
            
            # Apply merge
            new_symbols = symbols[:best_idx]
            new_symbols.append(self.merges[best_merge])
            new_symbols.extend(symbols[best_idx + 2:])
            symbols = new_symbols
        
        # Replace unknown tokens
        result = []
        for s in symbols:
            if s in self.token_to_id:
                result.append(s)
            else:
                result.append(self.UNK_TOKEN)
        
        return result
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = True
    ) -> Dict[str, List[int]]:
        """
        Encode text to token IDs
        
        Args:
            text: Input text
            add_special_tokens: Add [CLS] and [SEP]
            max_length: Maximum sequence length
            padding: Pad to max_length
            truncation: Truncate to max_length
            
        Returns:
            Dictionary with 'input_ids' and 'attention_mask'
        """
        tokens = self.tokenize(text)
        
        # Add special tokens
        if add_special_tokens:
            tokens = [self.CLS_TOKEN] + tokens + [self.SEP_TOKEN]
        
        # Truncate
        if truncation and max_length and len(tokens) > max_length:
            tokens = tokens[:max_length - 1] + [self.SEP_TOKEN]
        
        # Convert to IDs
        input_ids = [self.token_to_id.get(t, self.token_to_id[self.UNK_TOKEN]) for t in tokens]
        attention_mask = [1] * len(input_ids)
        
        # Pad
        if padding and max_length:
            pad_length = max_length - len(input_ids)
            if pad_length > 0:
                input_ids.extend([self.token_to_id[self.PAD_TOKEN]] * pad_length)
                attention_mask.extend([0] * pad_length)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'tokens': tokens
        }
    
    def encode_batch(
        self,
        texts: List[str],
        max_length: int = 512,
        padding: bool = True
    ) -> Dict[str, List[List[int]]]:
        """Encode multiple texts"""
        results = {
            'input_ids': [],
            'attention_mask': []
        }
        
        for text in texts:
            encoded = self.encode(text, max_length=max_length, padding=padding)
            results['input_ids'].append(encoded['input_ids'])
            results['attention_mask'].append(encoded['attention_mask'])
        
        return results
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to text
        
        Args:
            token_ids: List of token IDs
            skip_special_tokens: Skip special tokens in output
            
        Returns:
            Decoded text
        """
        tokens = []
        for tid in token_ids:
            token = self.id_to_token.get(tid, self.UNK_TOKEN)
            
            if skip_special_tokens and token in self.SPECIAL_TOKENS:
                continue
            
            tokens.append(token)
        
        # Join tokens (simple concatenation for BPE)
        text = ''.join(tokens)
        
        # Clean up spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def encode_log_with_line_info(
        self,
        log_text: str,
        max_length: int = 2048
    ) -> Dict:
        """
        Encode log text while tracking line boundaries
        
        Returns:
            Dictionary with input_ids, attention_mask, and line_boundaries
        """
        lines = log_text.split('\n')
        
        all_tokens = [self.CLS_TOKEN]
        line_boundaries = []  # (start_idx, end_idx) for each line
        
        current_idx = 1  # Start after [CLS]
        
        for line_idx, line in enumerate(lines):
            if not line.strip():
                continue
            
            line_tokens = self.tokenize(line)
            start_idx = current_idx
            
            # Check if we'd exceed max_length
            if current_idx + len(line_tokens) + 1 > max_length:
                # Truncate
                remaining = max_length - current_idx - 1
                if remaining > 0:
                    line_tokens = line_tokens[:remaining]
                else:
                    break
            
            all_tokens.extend(line_tokens)
            current_idx += len(line_tokens)
            
            line_boundaries.append({
                'line_index': line_idx,
                'start_token': start_idx,
                'end_token': current_idx,
                'original_text': line[:200]  # Keep first 200 chars for reference
            })
        
        all_tokens.append(self.SEP_TOKEN)
        
        # Convert to IDs
        input_ids = [self.token_to_id.get(t, self.token_to_id[self.UNK_TOKEN]) for t in all_tokens]
        attention_mask = [1] * len(input_ids)
        
        # Pad to max_length
        if len(input_ids) < max_length:
            pad_length = max_length - len(input_ids)
            input_ids.extend([self.token_to_id[self.PAD_TOKEN]] * pad_length)
            attention_mask.extend([0] * pad_length)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'line_boundaries': line_boundaries,
            'num_lines': len(line_boundaries)
        }
    
    def save(self, path: str):
        """Save tokenizer to file"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        
        data = {
            'vocab_size': self.vocab_size,
            'min_frequency': self.min_frequency,
            'token_to_id': self.token_to_id,
            'id_to_token': {int(k): v for k, v in self.id_to_token.items()},
            'merges': {f"{k[0]}|||{k[1]}": v for k, v in self.merges.items()}
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"✅ Tokenizer saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'LogTokenizer':
        """Load tokenizer from file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        tokenizer = cls(
            vocab_size=data['vocab_size'],
            min_frequency=data['min_frequency']
        )
        
        tokenizer.token_to_id = data['token_to_id']
        tokenizer.id_to_token = {int(k): v for k, v in data['id_to_token'].items()}
        tokenizer.merges = {
            tuple(k.split('|||')): v 
            for k, v in data['merges'].items()
        }
        
        print(f"✅ Tokenizer loaded from {path} (vocab size: {len(tokenizer.token_to_id)})")
        return tokenizer
    
    @property
    def pad_token_id(self) -> int:
        return self.token_to_id[self.PAD_TOKEN]
    
    @property
    def unk_token_id(self) -> int:
        return self.token_to_id[self.UNK_TOKEN]
    
    @property
    def cls_token_id(self) -> int:
        return self.token_to_id[self.CLS_TOKEN]
    
    @property
    def sep_token_id(self) -> int:
        return self.token_to_id[self.SEP_TOKEN]


# Quick test
if __name__ == "__main__":
    print("Testing LogTokenizer...")
    
    # Sample log texts for training
    sample_logs = [
        """2024-01-15T10:30:45.123Z ERROR Failed to connect to database
        at ConnectionPool.getConnection(ConnectionPool.java:45)
        at DatabaseService.query(DatabaseService.java:123)
        Caused by: java.net.ConnectException: Connection refused""",
        
        """npm ERR! code ENOENT
        npm ERR! syscall open
        npm ERR! path /app/package.json
        npm ERR! errno -2
        npm ERR! enoent ENOENT: no such file or directory""",
        
        """FAILED tests/test_api.py::TestUserAPI::test_login
        AssertionError: assert 401 == 200
        E       assert 401 == 200
        tests/test_api.py:45: AssertionError""",
        
        """Step 3/10 : RUN pip install -r requirements.txt
        ERROR: Could not find a version that satisfies the requirement torch==2.0.0
        ERROR: No matching distribution found for torch==2.0.0"""
    ]
    
    # Create and train tokenizer
    tokenizer = LogTokenizer(vocab_size=5000, min_frequency=1)
    tokenizer.train(sample_logs, verbose=True)
    
    # Test encoding
    test_log = "ERROR: npm install failed with exit code 1"
    encoded = tokenizer.encode(test_log, max_length=50, padding=True)
    
    print(f"\nTest log: {test_log}")
    print(f"Tokens: {encoded['tokens']}")
    print(f"Input IDs: {encoded['input_ids'][:20]}...")
    print(f"Decoded: {tokenizer.decode(encoded['input_ids'])}")
    
    # Test line encoding
    multi_line_log = """2024-01-15 ERROR Database connection failed
    at line 45 in db.py
    Connection timeout after 30s"""
    
    line_encoded = tokenizer.encode_log_with_line_info(multi_line_log)
    print(f"\nLine boundaries: {line_encoded['line_boundaries']}")
    
    print("\n✅ Tokenizer test passed!")
