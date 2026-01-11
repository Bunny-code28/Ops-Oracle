import os
import json
import glob
from datetime import datetime
from typing import List, Dict

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .rag_engine import RAGEngine
from core_modules.logsage_mvp import LogSageMVP


class BatchLogTrainer:
    """Batch training system for processing entire folders of logs"""
    
    def __init__(self, llm_api_key: str, llm_provider: str = 'openai'):
        self.rag_engine = RAGEngine()
        
        if llm_provider == 'gemini':
            model_name = 'gemini-1.5-flash'
        else:
            model_name = 'gpt-3.5-turbo'

        self.analyzer = LogSageMVP(
            llm_api_key=llm_api_key,       
            llm_provider=llm_provider,
            model=model_name,              
            verbose=False
        )
       
        self.training_stats = {
            'total_files': 0,
            'successful': 0,
            'failed': 0,
            'patterns_extracted': 0
        }
    
    def train_from_folder(self, folder_path: str, file_pattern: str = "*.log") -> Dict:
        """Train RAG model from all logs in a folder"""
        
        print("\n" + "="*80)
        print("🎓 BATCH TRAINING FROM FOLDER")
        print("="*80)
        print(f"📁 Folder: {folder_path}")
        print(f"📄 Pattern: {file_pattern}")
        
        log_files = []
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.endswith('.log') or file.endswith('.txt'):
                    log_files.append(os.path.join(root, file))
        
        if not log_files:
            log_files = glob.glob(os.path.join(folder_path, "**", file_pattern), recursive=True)
        
        if not log_files:
            print(f"❌ No log files found in {folder_path}")
            return self.training_stats
        
        print(f"📊 Found {len(log_files)} log files")
        print("-" * 50)
        
        self.training_stats['total_files'] = len(log_files)
        training_entries = []
        
        for idx, log_file in enumerate(log_files, 1):
            file_name = os.path.basename(log_file)
            print(f"\n[{idx}/{len(log_files)}] Processing: {file_name}")
            
            try:
                file_size = os.path.getsize(log_file)
                if file_size == 0:
                    print("   ⭕ Skipping empty file")
                    continue
                elif file_size > 10 * 1024 * 1024:
                    print("   ⭕ Skipping large file (>10MB)")
                    continue
                
                analysis = self.analyzer.analyze_failure(log_file)
                
                if analysis.get('status') == 'success':
                    root_causes = analysis.get('root_causes', [])
                    errors = analysis.get('identified_errors', [])
                    
                    if root_causes:
                        for i, root_cause in enumerate(root_causes):
                            entry = {
                                'root_cause': root_cause,
                                'error_pattern': errors[i].get('description', '') if i < len(errors) else '',
                                'error_type': errors[i].get('error_type', 'unknown') if i < len(errors) else 'unknown',
                                'severity': errors[i].get('severity', 'medium') if i < len(errors) else 'medium',
                                'solution': self._generate_solution(root_cause, errors),
                                'tools_used': self._suggest_tools(root_cause, errors),
                                'source_file': file_name,
                                'source_path': log_file,
                                'timestamp': datetime.now().isoformat(),
                                'success_rate': 0
                            }
                            training_entries.append(entry)
                            self.training_stats['patterns_extracted'] += 1
                        
                        self.training_stats['successful'] += 1
                        print(f"   ✅ Extracted {len(root_causes)} patterns")
                    else:
                        print("   ⚠️ No root causes identified")
                        self.training_stats['failed'] += 1
                else:
                    self.training_stats['failed'] += 1
                    print(f"   ❌ Analysis failed: {analysis.get('message', 'Unknown error')}")
                    
            except Exception as e:
                self.training_stats['failed'] += 1
                print(f"   ❌ Error: {str(e)}")
        
        if training_entries:
            print("\n" + "-"*50)
            print(f"📚 Training RAG model with {len(training_entries)} patterns...")
            
            result = self.rag_engine.train_on_logs(training_entries)
            
            os.makedirs("./training_data", exist_ok=True)
            training_file = f"./training_data/training_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            with open(training_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'stats': self.training_stats,
                    'entries': training_entries
                }, f, indent=2)
            
            print(f"\n💾 Training data saved to: {training_file}")
        else:
            print("\n⚠️ No training data extracted")
        
        print("\n" + "="*80)
        print("📊 TRAINING SUMMARY")
        print("="*80)
        print(f"Total files processed: {self.training_stats['total_files']}")
        print(f"Successful: {self.training_stats['successful']}")
        print(f"Failed: {self.training_stats['failed']}")
        print(f"Patterns extracted: {self.training_stats['patterns_extracted']}")
        print(f"Knowledge base size: {len(self.rag_engine.knowledge_base)} entries")
        
        return self.training_stats
    
    def _generate_solution(self, root_cause: str, errors: List[Dict]) -> Dict:
        """Generate solution metadata"""
        root_cause_lower = root_cause.lower()
        
        if 'test' in root_cause_lower:
            return {'approach': 'Fix test assertions or test data', 'priority': 'high'}
        elif 'dependency' in root_cause_lower or 'module' in root_cause_lower:
            return {'approach': 'Install missing packages or update versions', 'priority': 'high'}
        elif 'permission' in root_cause_lower:
            return {'approach': 'Fix file permissions or user access', 'priority': 'high'}
        elif 'database' in root_cause_lower or 'connection' in root_cause_lower:
            return {'approach': 'Check database configuration and connectivity', 'priority': 'critical'}
        elif 'build' in root_cause_lower or 'compilation' in root_cause_lower:
            return {'approach': 'Fix syntax errors or build configuration', 'priority': 'critical'}
        else:
            return {'approach': 'Investigate and fix the root cause', 'priority': 'medium'}
    
    def _suggest_tools(self, root_cause: str, errors: List[Dict]) -> List[str]:
        """Suggest remediation tools"""
        tools = []
        combined_text = root_cause.lower() + ' '.join([e.get('description', '').lower() for e in errors])
        
        if 'npm' in combined_text or 'node' in combined_text:
            tools.append('npm_clean_install')
        if 'pip' in combined_text or 'python' in combined_text:
            tools.append('pip_install')
        if 'test' in combined_text:
            tools.extend(['jest_clear_cache', 'run_specific_test'])
        if 'permission' in combined_text:
            tools.append('fix_file_permissions')
        if 'database' in combined_text:
            tools.extend(['restart_database', 'run_migrations'])
        if 'docker' in combined_text:
            tools.append('docker_rebuild')
        if 'cache' in combined_text:
            tools.append('clear_all_caches')
        
        return tools if tools else ['clear_all_caches']
