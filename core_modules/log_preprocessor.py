import re
import tiktoken
from typing import List, Tuple, Optional, Dict
from collections import defaultdict

class LogPreprocessor:
    def __init__(self, error_keywords=None):
        self.error_keywords = error_keywords or [
            'fatal', 'fail', 'panic', 'error', 'exit', 'kill',
            'no such file', 'err:', 'err!', 'failures:', 'err ',
            'missing', 'exception', 'cannot', 'ERROR', 'FAILED',
            'FATAL', 'Exception', 'Traceback', 'abort', 'crash',
            'denied', 'refused', 'timeout', 'not found'
        ]
        try:
            self.encoding = tiktoken.get_encoding("cl100k_base")
        except:
            self.encoding = None  # Handle if tiktoken not available
        
    def filter_key_logs(self, failed_log: str, success_logs: Optional[List[str]] = None) -> List[Tuple[int, str]]:
        """Filter log lines to identify potential error indicators."""
        lines = failed_log.split('\n')
        candidate_pool = []
        
        # Extract templates from success logs for diff
        success_patterns = set()
        if success_logs:
            for success_log in success_logs:
                for line in success_log.split('\n'):
                    normalized = self._normalize_log_line(line)
                    if normalized:
                        success_patterns.add(normalized)
        
        # Process failed log
        for idx, line in enumerate(lines):
            line_lower = line.lower()
            normalized = self._normalize_log_line(line)
            
            # Skip if line appears in success logs
            if normalized in success_patterns:
                continue
            
            # Check for error keywords
            if any(keyword in line_lower for keyword in self.error_keywords):
                candidate_pool.append((idx, line))
                continue
            
            # Prioritize log tail (last 30% of log)
            if idx >= len(lines) * 0.7:
                if self._is_potentially_important(line):
                    candidate_pool.append((idx, line))
        
        return self._deduplicate_candidates(candidate_pool)
    
    def expand_log_context(self, key_lines: List[Tuple[int, str]], full_log: str, 
                          before: int = 4, after: int = 6) -> List[Dict]:
        """Expand context around key error lines."""
        lines = full_log.split('\n')
        log_blocks = []
        processed_ranges = set()
        
        for line_idx, _ in key_lines:
            start = max(0, line_idx - before)
            end = min(len(lines), line_idx + after + 1)
            
            # Check for overlap with existing blocks
            overlaps_with = None
            for existing_start, existing_end in processed_ranges:
                if not (end < existing_start or start > existing_end):
                    overlaps_with = (existing_start, existing_end)
                    break
            
            if overlaps_with:
                # Merge overlapping blocks
                processed_ranges.remove(overlaps_with)
                start = min(start, overlaps_with[0])
                end = max(end, overlaps_with[1])
            
            processed_ranges.add((start, end))
        
        # Create log blocks from ranges
        for start, end in sorted(processed_ranges):
            block = {
                'start_line': start,
                'end_line': end - 1,
                'content': '\n'.join(lines[start:end]),
                'key_lines': [idx for idx, _ in key_lines if start <= idx < end]
            }
            log_blocks.append(block)
        
        return log_blocks
    
    def prune_to_token_limit(self, log_blocks: List[Dict], max_tokens: int = 22000) -> List[Dict]:
        """Prune log blocks to fit within token limit while preserving most important errors."""
        # Calculate weights for each block
        for block in log_blocks:
            block['weight'] = self._calculate_block_weight(block)
        
        # Sort by weight (highest first)
        sorted_blocks = sorted(log_blocks, key=lambda x: x['weight'], reverse=True)
        
        # Greedily select blocks within token limit
        selected_blocks = []
        total_tokens = 0
        
        for block in sorted_blocks:
            if self.encoding:
                block_tokens = len(self.encoding.encode(block['content']))
            else:
                # Estimate tokens if tiktoken not available
                block_tokens = len(block['content']) // 4
            
            if total_tokens + block_tokens <= max_tokens * 0.8:  # Leave 20% buffer
                selected_blocks.append(block)
                total_tokens += block_tokens
        
        # Sort selected blocks by line number for readability
        return sorted(selected_blocks, key=lambda x: x['start_line'])
    
    def _normalize_log_line(self, line: str) -> str:
        """Normalize log line by removing timestamps and specific values."""
        # Remove timestamps
        line = re.sub(r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}', '', line)
        line = re.sub(r'\[\d+\.\d+\]', '', line)
        line = re.sub(r'\d{2}:\d{2}:\d{2}', '', line)
        # Remove hex addresses
        line = re.sub(r'0x[0-9a-fA-F]+', 'HEX', line)
        # Remove numbers
        line = re.sub(r'\b\d+\b', 'NUM', line)
        # Remove UUIDs
        line = re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', 'UUID', line)
        return line.strip()
    
    def _is_potentially_important(self, line: str) -> bool:
        """Check if a line might be important even without error keywords."""
        indicators = [
            'test', 'assert', 'stack', 'trace', 'abort', 'core dump',
            'segfault', 'violation', 'terminated', 'failed to',
            'could not', 'unable to', 'not found', 'missing'
        ]
        return any(ind in line.lower() for ind in indicators)
    
    def _deduplicate_candidates(self, candidates: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
        """Remove duplicate or very similar log lines."""
        unique = []
        seen_patterns = set()
        
        for idx, line in candidates:
            normalized = self._normalize_log_line(line)
            if normalized and normalized not in seen_patterns:
                unique.append((idx, line))
                seen_patterns.add(normalized)
            elif not normalized and line not in seen_patterns:
                unique.append((idx, line))
                seen_patterns.add(line)
        
        return unique
    
    def _calculate_block_weight(self, block: Dict) -> float:
        """Calculate importance weight for a log block."""
        weight = 0.0
        content_lower = block['content'].lower()
        
        # Weight based on error keyword density
        for keyword in self.error_keywords:
            weight += content_lower.count(keyword) * 2
        
        # Bonus for having multiple key lines
        weight += len(block['key_lines']) * 3
        
        # Bonus for stack traces
        if 'traceback' in content_lower or 'stack trace' in content_lower:
            weight += 10
        
        # Bonus for test failures
        if 'test' in content_lower and ('fail' in content_lower or 'error' in content_lower):
            weight += 5
        
        # Bonus for assertion failures
        if 'assert' in content_lower:
            weight += 7
        
        # Bonus for compilation/build errors
        if 'compilation' in content_lower or 'build' in content_lower:
            weight += 6
        
        # Position weight (later in log = more important)
        position_factor = (block['start_line'] / 1000) * 2
        weight += position_factor
        
        return weight