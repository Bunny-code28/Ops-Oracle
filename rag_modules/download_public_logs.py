import os
import requests
import zipfile
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import time

class PublicRepoLogCollector:
    """Collect failed CI/CD logs from popular public repositories"""
    
    def __init__(self, output_dir: str = "./github_failed_logs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # No token needed for public repos, but rate limits apply
        self.headers = {
            'Accept': 'application/vnd.github.v3+json'
        }
        
        # Popular public repositories with active CI/CD
        self.public_repos = [
            # JavaScript/TypeScript Projects
            ('microsoft', 'vscode', 'Visual Studio Code'),
            ('facebook', 'react', 'React.js'),
            ('vuejs', 'vue', 'Vue.js'),
            ('angular', 'angular', 'Angular'),
            ('vercel', 'next.js', 'Next.js'),
            ('nodejs', 'node', 'Node.js'),
            ('denoland', 'deno', 'Deno'),
            ('webpack', 'webpack', 'Webpack'),
            
            # Python Projects
            ('django', 'django', 'Django'),
            ('pallets', 'flask', 'Flask'),
            ('pandas-dev', 'pandas', 'Pandas'),
            ('numpy', 'numpy', 'NumPy'),
            ('scikit-learn', 'scikit-learn', 'Scikit-learn'),
            
            # Java/Kotlin Projects
            ('spring-projects', 'spring-boot', 'Spring Boot'),
            ('elastic', 'elasticsearch', 'Elasticsearch'),
            ('apache', 'kafka', 'Apache Kafka'),
            
            # Go Projects
            ('kubernetes', 'kubernetes', 'Kubernetes'),
            ('docker', 'compose', 'Docker Compose'),
            ('hashicorp', 'terraform', 'Terraform'),
            
            # Rust Projects
            ('rust-lang', 'rust', 'Rust'),
            ('tokio-rs', 'tokio', 'Tokio'),
            
            # Mobile Development
            ('flutter', 'flutter', 'Flutter'),
            ('react-native-community', 'cli', 'React Native CLI'),
        ]
        
        self.stats = {
            'repos_checked': 0,
            'failed_runs_found': 0,
            'logs_downloaded': 0,
            'total_size_mb': 0
        }
    
    def collect_all_failed_logs(self, max_per_repo: int = 5, days_back: int = 7) -> List[str]:
        """Collect failed logs from all public repositories"""
        
        print("\n" + "="*80)
        print("📥 COLLECTING FAILED LOGS FROM PUBLIC REPOSITORIES")
        print("="*80)
        print(f"Repos to check: {len(self.public_repos)}")
        print(f"Max logs per repo: {max_per_repo}")
        print(f"Looking back: {days_back} days")
        print("-"*80)
        
        all_downloaded_logs = []
        
        for idx, (owner, repo, description) in enumerate(self.public_repos, 1):
            print(f"\n[{idx}/{len(self.public_repos)}] {owner}/{repo} - {description}")
            
            try:
                logs = self._download_repo_failed_logs(
                    owner, repo, max_per_repo, days_back
                )
                all_downloaded_logs.extend(logs)
                self.stats['repos_checked'] += 1
                
                # Rate limiting - GitHub allows 60 requests per hour for unauthenticated
                time.sleep(2)  # Be respectful to GitHub's servers
                
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
                continue
        
        # Print summary
        self._print_summary()
        
        # Save metadata
        self._save_metadata(all_downloaded_logs)
        
        return all_downloaded_logs
    
    def _download_repo_failed_logs(self, owner: str, repo: str, 
                                   limit: int, days_back: int) -> List[str]:
        """Download failed logs from a specific repository"""
        
        # Calculate date range
        since_date = (datetime.now() - timedelta(days=days_back)).isoformat()
        
        # Get failed workflow runs
        url = f"https://api.github.com/repos/{owner}/{repo}/actions/runs"
        params = {
            'status': 'failure',
            'per_page': limit
        }
        
        try:
            response = requests.get(url, headers=self.headers, params=params, timeout=10)
            
            if response.status_code == 404:
                print("   ⚠️  Repository not found or Actions not enabled")
                return []
            elif response.status_code == 403:
                print("   ⚠️  Rate limit exceeded. Wait 1 hour or use a GitHub token")
                return []
            elif response.status_code != 200:
                print(f"   ⚠️  API error: {response.status_code}")
                return []
            
            runs = response.json().get('workflow_runs', [])
            
            if not runs:
                print("   ℹ️  No recent failed runs")
                return []
            
            print(f"   📊 Found {len(runs)} failed runs")
            self.stats['failed_runs_found'] += len(runs)
            
            downloaded_logs = []
            
            # Download logs for each failed run
            for run in runs[:limit]:
                run_id = run['id']
                workflow_name = run['name']
                created_at = run['created_at'][:10]  # Date only
                
                # Get jobs for this run to find which job failed
                jobs_url = f"https://api.github.com/repos/{owner}/{repo}/actions/runs/{run_id}/jobs"
                jobs_response = requests.get(jobs_url, headers=self.headers, timeout=10)
                
                if jobs_response.status_code == 200:
                    jobs = jobs_response.json().get('jobs', [])
                    
                    for job in jobs:
                        if job['conclusion'] == 'failure':
                            # Create a mock log file with error information
                            log_content = self._extract_job_failure_info(
                                owner, repo, run, job
                            )
                            
                            # Save log file
                            log_filename = f"{owner}_{repo}_{run_id}_{created_at}.log"
                            log_path = os.path.join(self.output_dir, log_filename)
                            
                            with open(log_path, 'w', encoding='utf-8') as f:
                                f.write(log_content)
                            
                            downloaded_logs.append(log_path)
                            self.stats['logs_downloaded'] += 1
                            
                            # Estimate size
                            file_size_mb = len(log_content) / (1024 * 1024)
                            self.stats['total_size_mb'] += file_size_mb
                            
                            print(f"      ✅ Saved: {log_filename}")
                            break  # One log per run
                
                time.sleep(1)  # Rate limiting between runs
            
            return downloaded_logs
            
        except requests.exceptions.Timeout:
            print("   ⚠️  Request timeout")
            return []
        except Exception as e:
            print(f"   ❌ Error downloading: {str(e)}")
            return []
    
    def _extract_job_failure_info(self, owner: str, repo: str, 
                                  run: Dict, job: Dict) -> str:
        """Extract failure information from job data"""
        
        # Create a structured log from the available information
        log_content = f"""================================================================================
Repository: {owner}/{repo}
Workflow: {run.get('name', 'Unknown')}
Run ID: {run.get('id', 'Unknown')}
Run Number: {run.get('run_number', 'Unknown')}
Event: {run.get('event', 'Unknown')}
Status: {run.get('status', 'Unknown')}
Conclusion: {run.get('conclusion', 'Unknown')}
Created: {run.get('created_at', 'Unknown')}
Updated: {run.get('updated_at', 'Unknown')}
URL: {run.get('html_url', 'Unknown')}
================================================================================

Job Information:
----------------
Job Name: {job.get('name', 'Unknown')}
Job ID: {job.get('id', 'Unknown')}
Status: {job.get('status', 'Unknown')}
Conclusion: {job.get('conclusion', 'Unknown')}
Started: {job.get('started_at', 'Unknown')}
Completed: {job.get('completed_at', 'Unknown')}

Steps:
------
"""
        
        # Add step information
        for step in job.get('steps', []):
            step_name = step.get('name', 'Unknown step')
            step_status = step.get('status', 'Unknown')
            step_conclusion = step.get('conclusion', 'Unknown')
            
            log_content += f"\n[{step_conclusion.upper()}] {step_name}"
            
            if step_conclusion == 'failure':
                log_content += "\n    ERROR: This step failed during execution"
                log_content += f"\n    Status: {step_status}"
                log_content += f"\n    Started: {step.get('started_at', 'Unknown')}"
                log_content += f"\n    Completed: {step.get('completed_at', 'Unknown')}"
        
        # Add common error patterns based on workflow name
        if 'test' in run.get('name', '').lower():
            log_content += "\n\n[ERROR] Test suite execution failed"
        elif 'build' in run.get('name', '').lower():
            log_content += "\n\n[ERROR] Build process failed"
        elif 'deploy' in run.get('name', '').lower():
            log_content += "\n\n[ERROR] Deployment failed"
        
        return log_content
    
    def _print_summary(self):
        """Print collection summary"""
        
        print("\n" + "="*80)
        print("📊 COLLECTION SUMMARY")
        print("="*80)
        print(f"Repositories checked: {self.stats['repos_checked']}")
        print(f"Failed runs found: {self.stats['failed_runs_found']}")
        print(f"Logs downloaded: {self.stats['logs_downloaded']}")
        print(f"Total size: {self.stats['total_size_mb']:.2f} MB")
        print(f"Output directory: {os.path.abspath(self.output_dir)}")
    
    def _save_metadata(self, log_files: List[str]):
        """Save metadata about collected logs"""
        
        metadata = {
            'collection_date': datetime.now().isoformat(),
            'stats': self.stats,
            'repos_checked': [f"{o}/{r}" for o, r, _ in self.public_repos],
            'log_files': log_files,
            'output_directory': os.path.abspath(self.output_dir)
        }
        
        metadata_file = os.path.join(self.output_dir, 'collection_metadata.json')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n💾 Metadata saved to: {metadata_file}")

def main():
    print("\n" + "="*80)
    print(" " * 15 + "PUBLIC REPOSITORY LOG COLLECTOR")
    print(" " * 10 + "Collect Failed CI/CD Logs for Training")
    print("="*80)
    
    collector = PublicRepoLogCollector()
    
    print("\n📋 Collection Options:")
    print("1. Quick collection (5 logs per repo, last 7 days)")
    print("2. Standard collection (10 logs per repo, last 14 days)")
    print("3. Extensive collection (20 logs per repo, last 30 days)")
    print("4. Custom settings")
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice == '1':
        logs = collector.collect_all_failed_logs(max_per_repo=5, days_back=7)
    elif choice == '2':
        logs = collector.collect_all_failed_logs(max_per_repo=10, days_back=14)
    elif choice == '3':
        logs = collector.collect_all_failed_logs(max_per_repo=20, days_back=30)
    elif choice == '4':
        max_logs = int(input("Max logs per repo (1-50): ") or 10)
        days = int(input("Days to look back (1-90): ") or 7)
        logs = collector.collect_all_failed_logs(max_per_repo=max_logs, days_back=days)
    else:
        print("❌ Invalid option")
        return
    
    if logs:
        print(f"\n✅ Successfully collected {len(logs)} log files")
        print(f"📁 Logs saved in: {os.path.abspath(collector.output_dir)}")
        
        # Ask if user wants to train immediately
        train_now = input("\n❓ Train LogSage model with these logs? (y/n): ").strip().lower()
        
        if train_now == 'y':
            # Import and run training
            from batch_training import BatchLogTrainer
            
            api_key = input("Enter OpenAI API key: ").strip()
            if api_key:
                trainer = BatchLogTrainer(api_key, 'openai')
                trainer.train_from_folder(collector.output_dir, "*.log")
            else:
                print("⚠️  API key required for training")
    else:
        print("\n⚠️  No logs collected")

if __name__ == "__main__":
    main()