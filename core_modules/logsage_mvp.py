import json
import os
from datetime import datetime
from typing import List, Optional, Dict
import time
from .log_preprocessor import LogPreprocessor
from .llm_analyzer import LogAnalyzer

class LogSageMVP:
    def __init__(self, llm_api_key: str, llm_provider: str = 'openai', 
                 max_tokens: int = 22000, model: Optional[str] = None, verbose: bool = True):
        self.preprocessor = LogPreprocessor()
        self.analyzer = LogAnalyzer(
            llm_provider=llm_provider, 
            api_key=llm_api_key,
            model=model
        )
        self.max_tokens = max_tokens
        self.verbose = verbose
        
    def _log(self, message: str, level: str = "INFO"):
        """Print verbose logging messages"""
        if self.verbose:
            timestamp = datetime.now().strftime("%H:%M:%S")
            prefix = {
                "INFO": "ℹ️ ",
                "PROCESS": "⚙️ ",
                "SUCCESS": "✅",
                "WARNING": "⚠️ ",
                "ERROR": "❌",
                "RESULT": "📊"
            }.get(level, "  ")
            print(f"[{timestamp}] {prefix} {message}")
    
    def _print_separator(self):
        if self.verbose:
            print("-" * 80)
            
    def analyze_failure(self, failed_log_path: str, 
                       success_log_paths: Optional[List[str]] = None) -> Dict:
        """Main pipeline for analyzing CI/CD failure logs."""
        start_time = time.time()
        
        if self.verbose:
            self._log("Starting LogSage Analysis Pipeline", "INFO")
            self._print_separator()
        
        # 1. Read log files
        if self.verbose:
            self._log(f"Reading failed log: {failed_log_path}", "PROCESS")
        
        try:
            with open(failed_log_path, 'r', encoding='utf-8', errors='ignore') as f:
                failed_log = f.read()
        except FileNotFoundError:
            return {
                "status": "error",
                "message": f"Failed log file not found: {failed_log_path}",
                "processing_time": time.time() - start_time
            }
        
        log_lines = failed_log.split('\n')
        if self.verbose:
            self._log(f"  → Loaded {len(log_lines)} lines ({len(failed_log)} characters)", "INFO")
        
        success_logs = []
        if success_log_paths:
            if self.verbose:
                self._log(f"Reading {len(success_log_paths)} success log(s) for comparison", "PROCESS")
            for path in success_log_paths:
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        success_logs.append(content)
                        if self.verbose:
                            self._log(f"  → Loaded success log: {os.path.basename(path)}", "INFO")
                else:
                    if self.verbose:
                        self._log(f"  → Success log not found: {path}", "WARNING")
        
        if self.verbose:
            self._print_separator()
        
        # 2. Filter key error lines
        if self.verbose:
            self._log("Filtering for error indicators...", "PROCESS")
            self._log(f"  → Searching for keywords: {', '.join(self.preprocessor.error_keywords[:5])}...", "INFO")
        
        key_lines = self.preprocessor.filter_key_logs(failed_log, success_logs)
        
        if not key_lines:
            if self.verbose:
                self._log("No error indicators found in the log file", "ERROR")
            return {
                "status": "no_errors_found",
                "message": "No error indicators found in the log file",
                "processing_time": time.time() - start_time
            }
        
        if self.verbose:
            self._log(f"  → Found {len(key_lines)} potential error lines", "SUCCESS")
            
            # Show sample of detected errors
            if key_lines:
                self._log("  → Sample error lines detected:", "INFO")
                for line_num, line_content in key_lines[:3]:
                    truncated = line_content[:100] + "..." if len(line_content) > 100 else line_content
                    print(f"      Line {line_num}: {truncated}")
                if len(key_lines) > 3:
                    print(f"      ... and {len(key_lines) - 3} more")
        
        if self.verbose:
            self._print_separator()
        
        # 3. Expand context around errors
        if self.verbose:
            self._log("Expanding context around error lines...", "PROCESS")
            self._log(f"  → Adding 4 lines before and 6 lines after each error", "INFO")
        
        log_blocks = self.preprocessor.expand_log_context(key_lines, failed_log)
        
        if self.verbose:
            self._log(f"  → Created {len(log_blocks)} log blocks with context", "SUCCESS")
            total_chars = sum(len(block['content']) for block in log_blocks)
            self._log(f"  → Total size: {total_chars:,} characters", "INFO")
            self._print_separator()
        
        # 4. Prune to token limit
        if self.verbose:
            self._log("Optimizing for LLM token limits...", "PROCESS")
            self._log(f"  → Token limit: {self.max_tokens:,} tokens", "INFO")
        
        critical_blocks = self.preprocessor.prune_to_token_limit(
            log_blocks, 
            self.max_tokens
        )
        
        if self.verbose:
            self._log(f"  → Pruned to {len(critical_blocks)} most critical blocks", "SUCCESS")
            
            # Estimate token usage
            try:
                from tiktoken import get_encoding
                encoding = get_encoding("cl100k_base")
                total_tokens = sum(len(encoding.encode(block['content'])) for block in critical_blocks)
                self._log(f"  → Estimated tokens: {total_tokens:,}", "INFO")
            except:
                pass
            
            self._print_separator()
        
        # 5. Analyze with LLM
        if self.verbose:
            self._log(f"Sending to {self.analyzer.llm_provider.upper()} for analysis...", "PROCESS")
            self._log(f"  → Model: {self.analyzer.model}", "INFO")
            self._log(f"  → Analyzing {len(critical_blocks)} critical log blocks", "INFO")
        
        analysis_start = time.time()
        analysis_result = self.analyzer.analyze_logs(critical_blocks)
        analysis_time = time.time() - analysis_start
        
        if self.verbose:
            self._log(f"  → LLM analysis completed in {analysis_time:.2f} seconds", "SUCCESS")
            
            # Display root causes found
            if 'root_cause' in analysis_result and analysis_result['root_cause']:
                self._log("  → Root causes identified:", "RESULT")
                for i, cause in enumerate(analysis_result['root_cause'], 1):
                    print(f"      {i}. {cause}")
        
        if self.verbose:
            self._print_separator()
        
        # 6. Format and return results
        if self.verbose:
            self._log("Formatting final report...", "PROCESS")
        
        result = self._format_result(
            failed_log_path, 
            analysis_result, 
            critical_blocks,
            key_lines
        )
        
        total_time = time.time() - start_time
        result['processing_time'] = f"{total_time:.2f} seconds"
        
        if self.verbose:
            self._log(f"Analysis complete! Total time: {total_time:.2f} seconds", "SUCCESS")
            self._print_separator()
            
            # Summary statistics
            self._log("ANALYSIS SUMMARY:", "RESULT")
            print(f"  • Total errors found: {result.get('total_errors_found', 0)}")
            print(f"  • Root causes: {len(result.get('root_causes', []))}")
            print(f"  • Critical segments: {len(result.get('critical_log_segments', []))}")
            print(f"  • Processing time: {total_time:.2f} seconds")
        
        return result
    
    def generate_report(self, analysis_result: Dict) -> str:
        """Format analysis results into readable report."""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("LOGSAGE CI/CD FAILURE ANALYSIS REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"Timestamp: {analysis_result.get('analysis_timestamp', 'N/A')}")
        report_lines.append(f"Log File: {analysis_result.get('failed_log', 'N/A')}")
        report_lines.append(f"Status: {analysis_result.get('status', 'unknown')}")
        report_lines.append(f"Processing Time: {analysis_result.get('processing_time', 'N/A')}")
        report_lines.append("")
        
        # Root Causes
        report_lines.append("ROOT CAUSES:")
        report_lines.append("-" * 40)
        root_causes = analysis_result.get('root_causes', [])
        if root_causes:
            for i, cause in enumerate(root_causes, 1):
                report_lines.append(f"{i}. {cause}")
        else:
            report_lines.append("No root causes identified")
        report_lines.append("")
        
        # Identified Errors
        report_lines.append("IDENTIFIED ERRORS:")
        report_lines.append("-" * 40)
        errors = analysis_result.get('identified_errors', [])
        if errors:
            for error in errors:
                report_lines.append(f"• Lines {error.get('lines', [])}")
                report_lines.append(f"  Type: {error.get('error_type', 'Unknown')}")
                report_lines.append(f"  Description: {error.get('description', 'N/A')}")
                report_lines.append(f"  Severity: {error.get('severity', 'unknown')}")
                report_lines.append("")
        else:
            report_lines.append("No specific errors identified")
            report_lines.append("")
        
        # Critical Log Segments
        segments = analysis_result.get('critical_log_segments', [])
        if segments:
            report_lines.append("CRITICAL LOG SEGMENTS:")
            report_lines.append("-" * 40)
            for segment in segments[:3]:  # Limit to first 3
                # Truncate long segments
                if len(segment) > 200:
                    segment = segment[:200] + "..."
                report_lines.append(segment)
                report_lines.append("")
        
        report_lines.append("=" * 80)
        
        return "\n".join(report_lines)
    
    def _format_result(self, log_path: str, analysis: Dict, 
                      critical_blocks: List[Dict], key_lines: List) -> Dict:
        """Format the final result dictionary."""
        result = {
            "status": "success",
            "failed_log": log_path,
            "analysis_timestamp": datetime.now().isoformat(),
            "total_errors_found": len(key_lines),
            "root_causes": analysis.get('root_cause', []),
            "identified_errors": [],
            "critical_log_segments": []
        }
        
        # Process log analysis
        for item in analysis.get('log_analysis', []):
            for error_range in item.get('error_logs', []):
                if isinstance(error_range, list) and len(error_range) >= 1:
                    error_info = {
                        "lines": error_range,
                        "error_type": self._classify_error(item.get('analysis', '')),
                        "description": item.get('analysis', ''),
                        "severity": self._assess_severity(item.get('analysis', ''))
                    }
                    result["identified_errors"].append(error_info)
        
        # Add critical log segments
        for block in critical_blocks[:5]:  # Limit to top 5 blocks
            segment = f"Lines {block['start_line']}-{block['end_line']}: "
            content = block['content']
            if len(content) > 500:
                content = content[:500] + "..."
            result["critical_log_segments"].append(segment + content)
        
        return result
    
    def _classify_error(self, analysis: str) -> str:
        """Classify error type based on analysis."""
        analysis_lower = analysis.lower()
        
        if 'test' in analysis_lower:
            return "Unit test failure"
        elif 'compile' in analysis_lower or 'build' in analysis_lower:
            return "Compilation error"
        elif 'dependency' in analysis_lower or 'package' in analysis_lower or 'module' in analysis_lower:
            return "Dependency error"
        elif 'connection' in analysis_lower or 'network' in analysis_lower:
            return "Network error"
        elif 'permission' in analysis_lower or 'access' in analysis_lower:
            return "Permission error"
        elif 'docker' in analysis_lower or 'container' in analysis_lower:
            return "Container error"
        elif 'database' in analysis_lower or 'db' in analysis_lower:
            return "Database error"
        else:
            return "Runtime error"
    
    def _assess_severity(self, analysis: str) -> str:
        """Assess error severity."""
        critical_keywords = ['fatal', 'crash', 'abort', 'panic', 'segfault']
        high_keywords = ['error', 'fail', 'exception', 'refused', 'denied']
        
        analysis_lower = analysis.lower()
        
        if any(keyword in analysis_lower for keyword in critical_keywords):
            return "critical"
        elif any(keyword in analysis_lower for keyword in high_keywords):
            return "high"
        else:
            return "medium"