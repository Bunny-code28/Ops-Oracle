import requests
import os
import zipfile
import json
from typing import List, Optional
from datetime import datetime, timedelta

class GitHubLogsDownloader:
    """Download failed logs from GitHub Actions"""
    
    def __init__(self, github_token: Optional[str] = None):
        self.token = github_token
        self.headers = {
            'Accept': 'application/vnd.github.v3+json'
        }
        if self.token:
            self.headers['Authorization'] = f'token {self.token}'
        
        self.output_dir = "./github_failed_logs"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def download_failed_logs(self, owner: str, repo: str, 
                            limit: int = 10, days_back: int = 7) -> List[str]:
        """Download recent failed workflow logs"""
        
        print(f"\n📥 Downloading failed logs from {owner}/{repo}")
        print("-" * 50)
        
        # Get failed workflow runs
        url = f"https://api.github.com/repos/{owner}/{repo}/actions/runs"
        params = {
            'status': 'failure',
            'per_page': min(limit, 100)
        }
        
        try:
            response = requests.get(url, headers=self.headers, params=params, timeout=30)
            
            if response.status_code == 404:
                print(f"❌ Repository not found: {owner}/{repo}")
                return []
            elif response.status_code == 403:
                print(f"❌ Rate limit exceeded or access denied")
                return []
            elif response.status_code != 200:
                print(f"❌ API error: {response.status_code}")
                return []
            
            runs = response.json().get('workflow_runs', [])
            
            if not runs:
                print(f"ℹ️  No failed workflows found")
                return []
            
            print(f"📊 Found {len(runs)} failed workflow runs")
            
            downloaded_logs = []
            
            for run in runs[:limit]:
                run_id = run['id']
                run_name = run.get('name', 'Unknown')
                created_at = run.get('created_at', 'Unknown')
                
                print(f"\n🔍 Workflow: {run_name}")
                print(f"   ID: {run_id}")
                print(f"   Date: {created_at}")
                
                # Try to download logs
                log_file = self._download_run_logs(owner, repo, run_id)
                if log_file:
                    downloaded_logs.append(log_file)
            
            print(f"\n✅ Downloaded {len(downloaded_logs)} log files")
            return downloaded_logs
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Network error: {str(e)}")
            return []
    
    def _download_run_logs(self, owner: str, repo: str, run_id: int) -> Optional[str]:
        """Download logs for a specific run"""
        
        url = f"https://api.github.com/repos/{owner}/{repo}/actions/runs/{run_id}/logs"
        
        try:
            response = requests.get(url, headers=self.headers, allow_redirects=True, timeout=60)
            
            if response.status_code != 200:
                print(f"   ❌ Failed to download logs: {response.status_code}")
                return None
            
            # Save the zip file
            zip_path = os.path.join(self.output_dir, f"{owner}_{repo}_{run_id}.zip")
            with open(zip_path, 'wb') as f:
                f.write(response.content)
            
            # Extract the zip file
            try:
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    extract_dir = os.path.join(self.output_dir, f"{owner}_{repo}_{run_id}")
                    zip_ref.extractall(extract_dir)
                
                # Remove the zip file
                os.remove(zip_path)
                
                # Combine all log files
                combined_log = os.path.join(self.output_dir, f"{owner}_{repo}_{run_id}.log")
                
                with open(combined_log, 'w', encoding='utf-8') as outfile:
                    for root, dirs, files in os.walk(extract_dir):
                        for file in files:
                            if file.endswith('.txt'):
                                file_path = os.path.join(root, file)
                                with open(file_path, 'r', encoding='utf-8', errors='ignore') as infile:
                                    outfile.write(f"\n{'='*60}\n")
                                    outfile.write(f"Job: {file}\n")
                                    outfile.write(f"{'='*60}\n")
                                    outfile.write(infile.read())
                                    outfile.write("\n")
                
                # Clean up extracted directory
                import shutil
                shutil.rmtree(extract_dir)
                
                print(f"   ✅ Saved: {os.path.basename(combined_log)}")
                return combined_log
                
            except Exception as e:
                print(f"   ❌ Error extracting: {str(e)}")
                return None
                
        except requests.exceptions.RequestException as e:
            print(f"   ❌ Download error: {str(e)}")
            return None
    
    def get_public_failed_logs(self, max_per_repo: int = 2) -> List[str]:
        """Get failed logs from popular public repositories"""
        
        popular_repos = [
            ('microsoft', 'vscode'),
            ('facebook', 'react'),
            ('vercel', 'next.js'),
            ('vuejs', 'vue'),
            ('angular', 'angular')
        ]
        
        all_logs = []
        
        for owner, repo in popular_repos:
            print(f"\n🔍 Checking {owner}/{repo}...")
            logs = self.download_failed_logs(owner, repo, limit=max_per_repo)
            all_logs.extend(logs)
        
        return all_logs