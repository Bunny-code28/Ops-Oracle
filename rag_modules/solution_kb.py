"""
Solution Knowledge Base for LogSage
Stores error patterns and their specific remediation steps
"""

import json
import os
from typing import List, Dict, Optional
from datetime import datetime

# Pre-built knowledge base with common CI/CD errors and specific solutions
COMMON_SOLUTIONS = [
    # NPM / Node.js Errors
    {
        "error_type": "dependency_error",
        "error_patterns": [
            "npm ERR! ERESOLVE",
            "peer dependency",
            "could not resolve dependency",
            "conflicting peer dependency"
        ],
        "keywords": ["npm", "peer", "dependency", "ERESOLVE", "node_modules"],
        "root_cause": "NPM peer dependency conflict - package versions are incompatible",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Use legacy peer deps flag",
                "command": "npm install --legacy-peer-deps",
                "explanation": "This ignores peer dependency conflicts (quick fix)"
            },
            {
                "step": 2,
                "action": "Force install",
                "command": "npm install --force",
                "explanation": "Forces installation despite conflicts (use with caution)"
            },
            {
                "step": 3,
                "action": "Update the conflicting package",
                "command": "npm update <package-name>",
                "explanation": "Update the package causing the conflict to a compatible version"
            },
            {
                "step": 4,
                "action": "Clear npm cache and reinstall",
                "command": "rm -rf node_modules package-lock.json && npm cache clean --force && npm install",
                "explanation": "Clean slate reinstall - fixes corrupted dependencies"
            },
            {
                "step": 5,
                "action": "Check package.json for version conflicts",
                "command": "npm ls <package-name>",
                "explanation": "View dependency tree to identify the exact conflict"
            }
        ],
        "prevention": "Use npm-check-updates to keep dependencies in sync: npx npm-check-updates -u"
    },
    {
        "error_type": "dependency_error",
        "error_patterns": [
            "Module not found",
            "Cannot find module",
            "MODULE_NOT_FOUND"
        ],
        "keywords": ["module", "not found", "require", "import"],
        "root_cause": "Missing Node.js module - package not installed or wrong import path",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Install the missing module",
                "command": "npm install <module-name>",
                "explanation": "Install the package that's missing"
            },
            {
                "step": 2,
                "action": "Check import path",
                "command": None,
                "explanation": "Verify the import path is correct (case-sensitive on Linux)"
            },
            {
                "step": 3,
                "action": "Reinstall all dependencies",
                "command": "rm -rf node_modules && npm install",
                "explanation": "Fresh install of all dependencies"
            }
        ],
        "prevention": "Always run npm install after pulling changes from git"
    },
    
    # Python / Pip Errors
    {
        "error_type": "dependency_error",
        "error_patterns": [
            "pip install",
            "No matching distribution",
            "Could not find a version",
            "ResolutionImpossible"
        ],
        "keywords": ["pip", "python", "package", "version", "wheel"],
        "root_cause": "Python package installation failure - version conflict or missing package",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Upgrade pip",
                "command": "pip install --upgrade pip",
                "explanation": "Older pip versions have resolution issues"
            },
            {
                "step": 2,
                "action": "Use pip resolver backtracking",
                "command": "pip install <package> --use-deprecated=legacy-resolver",
                "explanation": "Use legacy resolver for complex dependency trees"
            },
            {
                "step": 3,
                "action": "Create fresh virtual environment",
                "command": "python -m venv venv --clear && source venv/bin/activate && pip install -r requirements.txt",
                "explanation": "Clean environment eliminates version conflicts"
            },
            {
                "step": 4,
                "action": "Pin compatible versions",
                "command": "pip install package==<specific-version>",
                "explanation": "Specify exact versions that are known to work together"
            }
        ],
        "prevention": "Use pip-tools or poetry for deterministic dependency resolution"
    },
    
    # Docker Errors
    {
        "error_type": "docker_error",
        "error_patterns": [
            "docker build",
            "COPY failed",
            "failed to solve",
            "error building image",
            "no such file or directory"
        ],
        "keywords": ["docker", "build", "image", "container", "COPY", "RUN"],
        "root_cause": "Docker build failure - missing files, wrong context, or Dockerfile error",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Check .dockerignore",
                "command": "cat .dockerignore",
                "explanation": "Ensure required files aren't being ignored"
            },
            {
                "step": 2,
                "action": "Build with no cache",
                "command": "docker build --no-cache -t <image-name> .",
                "explanation": "Rebuild from scratch without cached layers"
            },
            {
                "step": 3,
                "action": "Verify build context",
                "command": "docker build -t test . 2>&1 | head -20",
                "explanation": "Check what files are being sent to Docker daemon"
            },
            {
                "step": 4,
                "action": "Check file paths in Dockerfile",
                "command": None,
                "explanation": "Paths in COPY/ADD are relative to build context, not Dockerfile location"
            },
            {
                "step": 5,
                "action": "Prune Docker system",
                "command": "docker system prune -af && docker builder prune -af",
                "explanation": "Clear all caches, images, and build cache"
            }
        ],
        "prevention": "Use multi-stage builds and keep Dockerfile simple"
    },
    {
        "error_type": "docker_error",
        "error_patterns": [
            "pull access denied",
            "repository does not exist",
            "unauthorized",
            "authentication required"
        ],
        "keywords": ["docker", "pull", "unauthorized", "registry", "login"],
        "root_cause": "Docker registry authentication failure",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Login to Docker registry",
                "command": "docker login",
                "explanation": "Authenticate with Docker Hub or private registry"
            },
            {
                "step": 2,
                "action": "Check image name",
                "command": None,
                "explanation": "Verify image name and tag are correct (case-sensitive)"
            },
            {
                "step": 3,
                "action": "For private registries",
                "command": "docker login <registry-url>",
                "explanation": "Login to specific registry (e.g., gcr.io, ecr)"
            }
        ],
        "prevention": "Store registry credentials in CI/CD secrets"
    },
    
    # Test Failures
    {
        "error_type": "unit_test_failure",
        "error_patterns": [
            "FAILED",
            "AssertionError",
            "Expected",
            "to equal",
            "test failed"
        ],
        "keywords": ["test", "assert", "expect", "failed", "jest", "pytest", "mocha"],
        "root_cause": "Unit test assertion failure - expected vs actual mismatch",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Run specific failing test",
                "command": "npm test -- --testNamePattern='<test-name>' OR pytest <test_file>::<test_name> -v",
                "explanation": "Isolate and debug the specific failing test"
            },
            {
                "step": 2,
                "action": "Check test data/fixtures",
                "command": None,
                "explanation": "Verify test data hasn't changed or expired"
            },
            {
                "step": 3,
                "action": "Update snapshots (if applicable)",
                "command": "npm test -- -u OR pytest --snapshot-update",
                "explanation": "Update snapshots if intentional changes were made"
            },
            {
                "step": 4,
                "action": "Check environment variables",
                "command": "env | grep -i test",
                "explanation": "Ensure test environment is configured correctly"
            }
        ],
        "prevention": "Run tests locally before pushing: npm test or pytest"
    },
    
    # Compilation Errors
    {
        "error_type": "compilation_error",
        "error_patterns": [
            "error TS",
            "TypeScript",
            "type error",
            "Property .* does not exist",
            "Cannot find name"
        ],
        "keywords": ["typescript", "tsc", "type", "TS", "compile"],
        "root_cause": "TypeScript compilation error - type mismatch or missing declaration",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Run type check",
                "command": "npx tsc --noEmit",
                "explanation": "Check all TypeScript errors without building"
            },
            {
                "step": 2,
                "action": "Install missing type definitions",
                "command": "npm install -D @types/<package-name>",
                "explanation": "Add TypeScript definitions for third-party packages"
            },
            {
                "step": 3,
                "action": "Check tsconfig.json",
                "command": None,
                "explanation": "Verify compiler options and include/exclude paths"
            },
            {
                "step": 4,
                "action": "Clear TypeScript cache",
                "command": "rm -rf node_modules/.cache tsconfig.tsbuildinfo",
                "explanation": "Remove cached compilation data"
            }
        ],
        "prevention": "Enable strict mode in tsconfig.json and use IDE TypeScript integration"
    },
    {
        "error_type": "compilation_error",
        "error_patterns": [
            "javac",
            "cannot find symbol",
            "incompatible types",
            "java.lang",
            "BUILD FAILED"
        ],
        "keywords": ["java", "javac", "maven", "gradle", "compile"],
        "root_cause": "Java compilation error - syntax error, missing import, or type mismatch",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Clean and rebuild",
                "command": "mvn clean compile OR gradle clean build",
                "explanation": "Clean build removes stale class files"
            },
            {
                "step": 2,
                "action": "Check Java version",
                "command": "java -version && javac -version",
                "explanation": "Ensure Java version matches project requirements"
            },
            {
                "step": 3,
                "action": "Update dependencies",
                "command": "mvn dependency:resolve OR gradle dependencies",
                "explanation": "Refresh dependencies and check for conflicts"
            },
            {
                "step": 4,
                "action": "Check IDE settings",
                "command": None,
                "explanation": "Ensure IDE is using the same JDK as the build tool"
            }
        ],
        "prevention": "Use consistent Java versions across development and CI environments"
    },
    
    # Permission Errors
    {
        "error_type": "permission_error",
        "error_patterns": [
            "EACCES",
            "Permission denied",
            "access denied",
            "Operation not permitted"
        ],
        "keywords": ["permission", "denied", "access", "EACCES", "chmod"],
        "root_cause": "File or directory permission error",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Check file permissions",
                "command": "ls -la <file-or-directory>",
                "explanation": "View current permissions"
            },
            {
                "step": 2,
                "action": "Fix npm permissions (global)",
                "command": "sudo chown -R $(whoami) ~/.npm",
                "explanation": "Fix npm global package permissions"
            },
            {
                "step": 3,
                "action": "Fix script permissions",
                "command": "chmod +x <script-file>",
                "explanation": "Make script executable"
            },
            {
                "step": 4,
                "action": "Check CI/CD service account",
                "command": None,
                "explanation": "Ensure CI runner has required permissions"
            }
        ],
        "prevention": "Use npm ci instead of npm install in CI, avoid global installs"
    },
    
    # Network/Timeout Errors
    {
        "error_type": "network_error",
        "error_patterns": [
            "ETIMEDOUT",
            "ECONNREFUSED",
            "ENOTFOUND",
            "network error",
            "connection refused"
        ],
        "keywords": ["network", "timeout", "connection", "refused", "DNS"],
        "root_cause": "Network connectivity issue - service unreachable or DNS failure",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Check network connectivity",
                "command": "curl -I https://registry.npmjs.org OR ping google.com",
                "explanation": "Verify basic network connectivity"
            },
            {
                "step": 2,
                "action": "Check DNS resolution",
                "command": "nslookup <hostname>",
                "explanation": "Verify DNS is resolving correctly"
            },
            {
                "step": 3,
                "action": "Set registry mirror",
                "command": "npm config set registry https://registry.npmmirror.com",
                "explanation": "Use alternate registry if main is unreachable"
            },
            {
                "step": 4,
                "action": "Increase timeout",
                "command": "npm config set fetch-timeout 60000",
                "explanation": "Increase timeout for slow connections"
            },
            {
                "step": 5,
                "action": "Retry the operation",
                "command": None,
                "explanation": "Transient network issues often resolve on retry"
            }
        ],
        "prevention": "Configure CI retry logic and use caching for dependencies"
    },
    {
        "error_type": "timeout_error",
        "error_patterns": [
            "timeout",
            "exceeded",
            "timed out",
            "deadline exceeded"
        ],
        "keywords": ["timeout", "exceeded", "deadline", "slow"],
        "root_cause": "Operation timed out - process took too long",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Increase timeout limit",
                "command": None,
                "explanation": "Adjust timeout in CI config (e.g., timeout: 30m in GitHub Actions)"
            },
            {
                "step": 2,
                "action": "Add caching",
                "command": None,
                "explanation": "Cache dependencies to speed up builds"
            },
            {
                "step": 3,
                "action": "Parallelize tests",
                "command": "npm test -- --maxWorkers=4 OR pytest -n 4",
                "explanation": "Run tests in parallel to reduce total time"
            },
            {
                "step": 4,
                "action": "Check for infinite loops",
                "command": None,
                "explanation": "Review code for hanging operations or infinite loops"
            }
        ],
        "prevention": "Set appropriate timeouts and optimize slow operations"
    },
    
    # Memory Errors
    {
        "error_type": "memory_error",
        "error_patterns": [
            "JavaScript heap out of memory",
            "MemoryError",
            "OOM",
            "Out of memory",
            "ENOMEM"
        ],
        "keywords": ["memory", "heap", "OOM", "allocation"],
        "root_cause": "Out of memory - process exceeded available memory",
        "severity": "critical",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Increase Node.js memory",
                "command": "export NODE_OPTIONS='--max-old-space-size=4096'",
                "explanation": "Increase Node.js heap to 4GB"
            },
            {
                "step": 2,
                "action": "For CI runners",
                "command": None,
                "explanation": "Use larger runner instance or increase memory allocation"
            },
            {
                "step": 3,
                "action": "Optimize build process",
                "command": None,
                "explanation": "Split large builds, reduce parallel processes"
            },
            {
                "step": 4,
                "action": "Check for memory leaks",
                "command": "node --inspect <script>",
                "explanation": "Profile memory usage to find leaks"
            }
        ],
        "prevention": "Monitor memory usage, set resource limits in CI config"
    },
    
    # Configuration Errors
    {
        "error_type": "configuration_error",
        "error_patterns": [
            "missing environment variable",
            "config not found",
            "invalid configuration",
            "undefined",
            "env var"
        ],
        "keywords": ["config", "environment", "env", "variable", "missing"],
        "root_cause": "Missing or invalid configuration - environment variable or config file issue",
        "severity": "error",
        "remediation_steps": [
            {
                "step": 1,
                "action": "Check environment variables",
                "command": "env | sort",
                "explanation": "List all environment variables"
            },
            {
                "step": 2,
                "action": "Verify .env file",
                "command": "cat .env.example",
                "explanation": "Check required variables from example file"
            },
            {
                "step": 3,
                "action": "Set missing variable",
                "command": "export VAR_NAME=value",
                "explanation": "Set the missing environment variable"
            },
            {
                "step": 4,
                "action": "Check CI/CD secrets",
                "command": None,
                "explanation": "Ensure secrets are configured in CI settings"
            }
        ],
        "prevention": "Use .env.example template and validate config at startup"
    }
]


class SolutionKnowledgeBase:
    """Enhanced knowledge base with pre-built solutions and learning capability"""
    
    def __init__(self, kb_path: str = "./models/solution_kb.json"):
        self.kb_path = kb_path
        self.solutions = []
        self.custom_solutions = []
        
        # Load existing KB or initialize with common solutions
        self.load()
    
    def load(self):
        """Load knowledge base from file"""
        os.makedirs(os.path.dirname(self.kb_path), exist_ok=True)
        
        if os.path.exists(self.kb_path):
            try:
                with open(self.kb_path, 'r') as f:
                    data = json.load(f)
                    self.custom_solutions = data.get('custom_solutions', [])
                    print(f"📚 Loaded {len(self.custom_solutions)} custom solutions from knowledge base")
            except Exception as e:
                print(f"⚠️ Could not load knowledge base: {e}")
                self.custom_solutions = []
        
        # Always include common solutions
        self.solutions = COMMON_SOLUTIONS + self.custom_solutions
    
    def save(self):
        """Save custom solutions to file"""
        os.makedirs(os.path.dirname(self.kb_path), exist_ok=True)
        
        with open(self.kb_path, 'w') as f:
            json.dump({
                'custom_solutions': self.custom_solutions,
                'updated_at': datetime.now().isoformat()
            }, f, indent=2)
        
        print(f"💾 Saved {len(self.custom_solutions)} custom solutions")
    
    def search(self, log_content: str, error_type: str = None, top_k: int = 3) -> List[Dict]:
        """Search for matching solutions based on log content and error type"""
        log_lower = log_content.lower()
        matches = []
        
        for solution in self.solutions:
            score = 0
            matched_patterns = []
            
            # Check error patterns
            for pattern in solution.get('error_patterns', []):
                if pattern.lower() in log_lower:
                    score += 10
                    matched_patterns.append(pattern)
            
            # Check keywords
            for keyword in solution.get('keywords', []):
                if keyword.lower() in log_lower:
                    score += 2
            
            # Bonus if error type matches
            if error_type and solution.get('error_type') == error_type:
                score += 5
            
            if score > 0:
                matches.append({
                    'solution': solution,
                    'score': score,
                    'matched_patterns': matched_patterns,
                    'confidence': min(score / 30, 1.0)  # Normalize to 0-1
                })
        
        # Sort by score
        matches.sort(key=lambda x: x['score'], reverse=True)
        
        return matches[:top_k]
    
    def add_solution(self, error_type: str, error_patterns: List[str], 
                     keywords: List[str], root_cause: str, 
                     remediation_steps: List[Dict], severity: str = "error",
                     prevention: str = None):
        """Add a new custom solution to the knowledge base"""
        
        new_solution = {
            "error_type": error_type,
            "error_patterns": error_patterns,
            "keywords": keywords,
            "root_cause": root_cause,
            "severity": severity,
            "remediation_steps": remediation_steps,
            "prevention": prevention,
            "added_at": datetime.now().isoformat(),
            "source": "user_added"
        }
        
        self.custom_solutions.append(new_solution)
        self.solutions = COMMON_SOLUTIONS + self.custom_solutions
        self.save()
        
        print(f"✅ Added new solution for: {root_cause}")
        return new_solution
    
    def add_from_analysis(self, error_type: str, log_content: str, 
                          root_causes: List[str], remediation_steps: List[str]):
        """Add solution from a successful analysis"""
        
        # Extract error patterns from log (first 5 error-like lines)
        error_patterns = []
        for line in log_content.split('\n'):
            line_lower = line.lower()
            if any(kw in line_lower for kw in ['error', 'failed', 'err!', 'exception']):
                # Clean and truncate
                clean_line = line.strip()[:100]
                if clean_line and clean_line not in error_patterns:
                    error_patterns.append(clean_line)
                    if len(error_patterns) >= 5:
                        break
        
        # Format remediation steps
        formatted_steps = []
        for i, step in enumerate(remediation_steps, 1):
            formatted_steps.append({
                "step": i,
                "action": step,
                "command": None,
                "explanation": ""
            })
        
        return self.add_solution(
            error_type=error_type,
            error_patterns=error_patterns,
            keywords=error_type.split('_'),
            root_cause=root_causes[0] if root_causes else "Unknown error",
            remediation_steps=formatted_steps
        )
    
    def get_remediation_text(self, solution_match: Dict) -> str:
        """Format remediation steps as readable text"""
        solution = solution_match['solution']
        lines = []
        
        lines.append(f"🎯 Root Cause: {solution['root_cause']}")
        lines.append(f"📊 Severity: {solution['severity'].upper()}")
        lines.append(f"🔍 Confidence: {solution_match['confidence']:.0%}")
        lines.append("")
        lines.append("📋 Remediation Steps:")
        
        for step in solution.get('remediation_steps', []):
            lines.append(f"   {step['step']}. {step['action']}")
            if step.get('command'):
                lines.append(f"      Command: {step['command']}")
            if step.get('explanation'):
                lines.append(f"      → {step['explanation']}")
        
        if solution.get('prevention'):
            lines.append("")
            lines.append(f"🛡️ Prevention: {solution['prevention']}")
        
        return '\n'.join(lines)
    
    def get_stats(self) -> Dict:
        """Get knowledge base statistics"""
        return {
            'total_solutions': len(self.solutions),
            'builtin_solutions': len(COMMON_SOLUTIONS),
            'custom_solutions': len(self.custom_solutions),
            'error_types': list(set(s['error_type'] for s in self.solutions))
        }


# Quick test
if __name__ == "__main__":
    kb = SolutionKnowledgeBase()
    
    # Test search
    test_log = """
    npm ERR! code ERESOLVE
    npm ERR! ERESOLVE could not resolve
    npm ERR! peer react@"^18.0.0" from @testing-library/react@14.0.0
    """
    
    matches = kb.search(test_log)
    
    print("\n🔍 Search Results:")
    for match in matches:
        print(f"\n{kb.get_remediation_text(match)}")
    
    print(f"\n📊 KB Stats: {kb.get_stats()}")
