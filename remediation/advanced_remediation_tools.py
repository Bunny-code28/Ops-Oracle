import subprocess
import os
import json
import requests
from typing import Dict, List, Any, Optional

class AdvancedRemediationTools:
    """Comprehensive tool registry for CI/CD remediation"""
    
    def __init__(self):
        self.tools = {
            # Package Management Tools
            "npm_install": {
                "func": self.npm_install,
                "description": "Install npm dependencies",
                "category": "package_management"
            },
            "npm_clean_install": {
                "func": self.npm_clean_install,
                "description": "Clean install npm dependencies (removes node_modules)",
                "category": "package_management"
            },
            "pip_install": {
                "func": self.pip_install,
                "description": "Install Python dependencies",
                "category": "package_management"
            },
            "yarn_install": {
                "func": self.yarn_install,
                "description": "Install Yarn dependencies",
                "category": "package_management"
            },
            
            # Build Tools
            "gradle_clean_build": {
                "func": self.gradle_clean_build,
                "description": "Clean and rebuild Gradle project",
                "category": "build"
            },
            "maven_clean_install": {
                "func": self.maven_clean_install,
                "description": "Clean and install Maven project",
                "category": "build"
            },
            "docker_rebuild": {
                "func": self.docker_rebuild,
                "description": "Rebuild Docker containers",
                "category": "build"
            },
            
            # Testing Tools
            "jest_clear_cache": {
                "func": self.jest_clear_cache,
                "description": "Clear Jest test cache",
                "category": "testing"
            },
            "pytest_clear_cache": {
                "func": self.pytest_clear_cache,
                "description": "Clear pytest cache",
                "category": "testing"
            },
            "run_specific_test": {
                "func": self.run_specific_test,
                "description": "Run a specific test file or suite",
                "category": "testing"
            },
            
            # Version Control Tools
            "git_clean": {
                "func": self.git_clean,
                "description": "Clean untracked files from repository",
                "category": "vcs"
            },
            "git_reset_hard": {
                "func": self.git_reset_hard,
                "description": "Reset repository to last commit",
                "category": "vcs"
            },
            "git_pull_latest": {
                "func": self.git_pull_latest,
                "description": "Pull latest changes from remote",
                "category": "vcs"
            },
            
            # Environment Tools
            "update_env_file": {
                "func": self.update_env_file,
                "description": "Update .env file with new values",
                "category": "environment"
            },
            "create_env_file": {
                "func": self.create_env_file,
                "description": "Create a new .env file from template",
                "category": "environment"
            },
            
            # Database Tools
            "restart_database": {
                "func": self.restart_database,
                "description": "Restart database service",
                "category": "database"
            },
            "run_migrations": {
                "func": self.run_migrations,
                "description": "Run database migrations",
                "category": "database"
            },
            
            # Cache Management
            "clear_all_caches": {
                "func": self.clear_all_caches,
                "description": "Clear all known caches",
                "category": "cache"
            },
            
            # File System Tools
            "fix_file_permissions": {
                "func": self.fix_file_permissions,
                "description": "Fix file and directory permissions",
                "category": "filesystem"
            },
            "create_missing_directories": {
                "func": self.create_missing_directories,
                "description": "Create required directories",
                "category": "filesystem"
            }
        }
    
    def get_user_confirmation(self, tool_name: str, params: Dict) -> bool:
        """Get user confirmation before executing a tool"""
        
        print(f"\n🔧 Tool: {tool_name}")
        print(f"📝 Description: {self.tools[tool_name]['description']}")
        print(f"⚙️  Parameters: {json.dumps(params, indent=2)}")
        
        response = input("\n❓ Execute this tool? (y/n/skip): ").lower().strip()
        
        if response == 'skip':
            print("⏭️  Skipping this tool...")
            return False
        elif response == 'y':
            return True
        else:
            print("❌ Tool execution cancelled")
            return False
    
    def execute_with_confirmation(self, tool_name: str, params: Dict = None) -> Dict:
        """Execute a tool with user confirmation"""
        
        if tool_name not in self.tools:
            return {"success": False, "error": f"Tool '{tool_name}' not found"}
        
        if params is None:
            params = {}
        
        # Get user confirmation
        if not self.get_user_confirmation(tool_name, params):
            return {"success": False, "message": "Skipped by user"}
        
        # Execute the tool
        try:
            tool_func = self.tools[tool_name]["func"]
            result = tool_func(**params)
            print(f"✅ {result.get('message', 'Tool executed successfully')}")
            return result
        except Exception as e:
            error_msg = f"Error executing {tool_name}: {str(e)}"
            print(f"❌ {error_msg}")
            return {"success": False, "error": error_msg}
    
    # Tool Implementations
    
    def npm_install(self, package: Optional[str] = None) -> Dict:
        """Install npm dependencies"""
        cmd = f"npm install {package}" if package else "npm install"
        return self._run_command(cmd, "NPM install completed")
    
    def npm_clean_install(self) -> Dict:
        """Clean install npm dependencies"""
        commands = [
            "rm -rf node_modules package-lock.json",
            "npm cache clean --force",
            "npm install"
        ]
        return self._run_commands(commands, "NPM clean install completed")
    
    def pip_install(self, requirements_file: str = "requirements.txt") -> Dict:
        """Install Python dependencies"""
        cmd = f"pip install -r {requirements_file}"
        return self._run_command(cmd, "Python dependencies installed")
    
    def yarn_install(self) -> Dict:
        """Install Yarn dependencies"""
        return self._run_command("yarn install", "Yarn dependencies installed")
    
    def gradle_clean_build(self) -> Dict:
        """Clean and rebuild Gradle project"""
        commands = ["./gradlew clean", "./gradlew build"]
        return self._run_commands(commands, "Gradle build completed")
    
    def maven_clean_install(self) -> Dict:
        """Clean and install Maven project"""
        return self._run_command("mvn clean install", "Maven build completed")
    
    def docker_rebuild(self, service: Optional[str] = None) -> Dict:
        """Rebuild Docker containers"""
        if service:
            cmd = f"docker-compose up -d --build {service}"
        else:
            cmd = "docker-compose up -d --build"
        return self._run_command(cmd, "Docker rebuild completed")
    
    def jest_clear_cache(self) -> Dict:
        """Clear Jest test cache"""
        return self._run_command("jest --clearCache", "Jest cache cleared")
    
    def pytest_clear_cache(self) -> Dict:
        """Clear pytest cache"""
        return self._run_command("pytest --cache-clear", "Pytest cache cleared")
    
    def run_specific_test(self, test_path: str) -> Dict:
        """Run a specific test file"""
        # Detect test runner based on file extension
        if test_path.endswith('.py'):
            cmd = f"pytest {test_path}"
        elif test_path.endswith(('.js', '.ts', '.jsx', '.tsx')):
            cmd = f"npm test {test_path}"
        else:
            cmd = f"npm test {test_path}"
        
        return self._run_command(cmd, f"Test {test_path} executed")
    
    def git_clean(self) -> Dict:
        """Clean untracked files"""
        return self._run_command("git clean -fd", "Git repository cleaned")
    
    def git_reset_hard(self, commit: Optional[str] = None) -> Dict:
        """Reset to specific commit or HEAD"""
        cmd = f"git reset --hard {commit}" if commit else "git reset --hard HEAD"
        return self._run_command(cmd, "Git reset completed")
    
    def git_pull_latest(self) -> Dict:
        """Pull latest changes"""
        return self._run_command("git pull origin main", "Latest changes pulled")
    
    def update_env_file(self, key: str, value: str) -> Dict:
        """Update .env file"""
        try:
            env_path = ".env"
            lines = []
            
            if os.path.exists(env_path):
                with open(env_path, 'r') as f:
                    lines = f.readlines()
            
            # Update or add the key
            key_found = False
            for i, line in enumerate(lines):
                if line.startswith(f"{key}="):
                    lines[i] = f"{key}={value}\n"
                    key_found = True
                    break
            
            if not key_found:
                lines.append(f"{key}={value}\n")
            
            with open(env_path, 'w') as f:
                f.writelines(lines)
            
            return {"success": True, "message": f"Updated {key} in .env"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def create_env_file(self, template_path: str = ".env.example") -> Dict:
        """Create .env from template"""
        try:
            if os.path.exists(template_path):
                with open(template_path, 'r') as src:
                    with open('.env', 'w') as dst:
                        dst.write(src.read())
                return {"success": True, "message": ".env file created from template"}
            else:
                return {"success": False, "error": "Template file not found"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def restart_database(self, db_type: str = "postgresql") -> Dict:
        """Restart database service"""
        commands = {
            "postgresql": "sudo systemctl restart postgresql",
            "mysql": "sudo systemctl restart mysql",
            "mongodb": "sudo systemctl restart mongod",
            "docker": "docker-compose restart db"
        }
        cmd = commands.get(db_type, commands["postgresql"])
        return self._run_command(cmd, f"{db_type} restarted")
    
    def run_migrations(self, framework: str = "django") -> Dict:
        """Run database migrations"""
        commands = {
            "django": "python manage.py migrate",
            "rails": "rails db:migrate",
            "laravel": "php artisan migrate",
            "node": "npm run migrate"
        }
        cmd = commands.get(framework, commands["django"])
        return self._run_command(cmd, "Migrations completed")
    
    def clear_all_caches(self) -> Dict:
        """Clear all known caches"""
        commands = [
            "npm cache clean --force",
            "pip cache purge",
            "jest --clearCache",
            "rm -rf .cache",
            "rm -rf tmp/cache"
        ]
        results = []
        for cmd in commands:
            try:
                subprocess.run(cmd, shell=True, capture_output=True, text=True)
                results.append(f"✓ {cmd}")
            except:
                results.append(f"✗ {cmd}")
        
        return {"success": True, "message": "Caches cleared", "details": results}
    
    def fix_file_permissions(self, path: str = ".", permissions: str = "755") -> Dict:
        """Fix file permissions"""
        cmd = f"chmod -R {permissions} {path}"
        return self._run_command(cmd, f"Permissions fixed for {path}")
    
    def create_missing_directories(self, directories: List[str]) -> Dict:
        """Create required directories"""
        try:
            for directory in directories:
                os.makedirs(directory, exist_ok=True)
            return {"success": True, "message": f"Created {len(directories)} directories"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _run_command(self, command: str, success_message: str) -> Dict:
        """Helper to run a single command"""
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True)
            if result.returncode == 0:
                return {"success": True, "message": success_message, "output": result.stdout}
            else:
                return {"success": False, "error": result.stderr}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _run_commands(self, commands: List[str], success_message: str) -> Dict:
        """Helper to run multiple commands"""
        try:
            for cmd in commands:
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
                if result.returncode != 0:
                    return {"success": False, "error": f"Failed at: {cmd}\n{result.stderr}"}
            return {"success": True, "message": success_message}
        except Exception as e:
            return {"success": False, "error": str(e)}