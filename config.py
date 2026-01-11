"""
LogSage Configuration Loader

Loads configuration from:
1. .env file (API keys and secrets)
2. config.json (settings and preferences)
3. Environment variables (override)

Priority: Environment Variables > .env > config.json > defaults
"""

import os
import json
from typing import Optional, Dict, Any
from pathlib import Path


class Config:
    """
    Configuration manager for LogSage
    
    Usage:
        from config import config
        
        api_key = config.get_api_key('gemini')
        provider = config.get('llm.provider')
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if Config._initialized:
            return
            
        self.project_root = Path(__file__).parent
        self.env_vars: Dict[str, str] = {}
        self.json_config: Dict[str, Any] = {}
        
        # Load configurations
        self._load_env_file()
        self._load_json_config()
        
        Config._initialized = True
    
    def _load_env_file(self):
        """Load variables from .env file"""
        env_path = self.project_root / '.env'
        
        if not env_path.exists():
            # Check for .env.example and prompt user
            example_path = self.project_root / '.env.example'
            if example_path.exists():
                print("⚠️  No .env file found!")
                print(f"   Please copy .env.example to .env and add your API keys:")
                print(f"   cp {example_path} {env_path}")
            return
        
        try:
            with open(env_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    
                    # Skip comments and empty lines
                    if not line or line.startswith('#'):
                        continue
                    
                    # Parse KEY=VALUE
                    if '=' in line:
                        key, value = line.split('=', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        # Remove quotes if present
                        if value.startswith('"') and value.endswith('"'):
                            value = value[1:-1]
                        elif value.startswith("'") and value.endswith("'"):
                            value = value[1:-1]
                        
                        # Don't store placeholder values
                        if value and not value.startswith('your_') and value != 'your_api_key_here':
                            self.env_vars[key] = value
            
            if self.env_vars:
                print(f"✅ Loaded configuration from .env")
                
        except Exception as e:
            print(f"⚠️  Error loading .env: {e}")
    
    def _load_json_config(self):
        """Load settings from config.json"""
        config_path = self.project_root / 'config.json'
        
        if not config_path.exists():
            return
        
        try:
            with open(config_path, 'r') as f:
                self.json_config = json.load(f)
        except Exception as e:
            print(f"⚠️  Error loading config.json: {e}")
    
    def get_api_key(self, provider: Optional[str] = None) -> Optional[str]:
        """
        Get API key for specified provider
        
        Args:
            provider: 'openai', 'anthropic', 'gemini', or None for default
            
        Returns:
            API key string or None if not found
        """
        if provider is None:
            provider = self.get('llm.provider', 'gemini')
        
        provider = provider.lower()
        
        # Map provider to env variable name
        key_mapping = {
            'openai': ['OPENAI_API_KEY', 'OPENAI_KEY'],
            'anthropic': ['ANTHROPIC_API_KEY', 'ANTHROPIC_KEY', 'CLAUDE_API_KEY'],
            'gemini': ['GEMINI_API_KEY', 'GOOGLE_API_KEY', 'GOOGLE_GENERATIVE_AI_KEY'],
            'github': ['GITHUB_TOKEN', 'GH_TOKEN']
        }
        
        possible_keys = key_mapping.get(provider, [f'{provider.upper()}_API_KEY'])
        
        # Check in order: env vars > .env file
        for key_name in possible_keys:
            # First check environment variables
            value = os.environ.get(key_name)
            if value:
                return value
            
            # Then check .env file
            value = self.env_vars.get(key_name)
            if value:
                return value
        
        return None
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key_path: Dot-separated path (e.g., 'llm.provider', 'training.epochs')
            default: Default value if not found
            
        Returns:
            Configuration value
        """
        # First check environment variable (uppercase, dots to underscores)
        env_key = key_path.upper().replace('.', '_')
        env_value = os.environ.get(env_key) or self.env_vars.get(env_key)
        if env_value is not None:
            return self._convert_type(env_value, default)
        
        # Then check JSON config
        keys = key_path.split('.')
        value = self.json_config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def _convert_type(self, value: str, reference: Any) -> Any:
        """Convert string value to appropriate type based on reference"""
        if reference is None:
            return value
        
        if isinstance(reference, bool):
            return value.lower() in ('true', '1', 'yes', 'on')
        elif isinstance(reference, int):
            try:
                return int(value)
            except ValueError:
                return reference
        elif isinstance(reference, float):
            try:
                return float(value)
            except ValueError:
                return reference
        
        return value
    
    def get_provider(self) -> str:
        """Get the default LLM provider"""
        # Check env var first
        provider = os.environ.get('DEFAULT_LLM_PROVIDER') or self.env_vars.get('DEFAULT_LLM_PROVIDER')
        if provider:
            return provider.lower()
        
        return self.get('llm.provider', 'gemini')
    
    def get_model(self, provider: Optional[str] = None) -> Optional[str]:
        """Get the model name for specified provider"""
        if provider is None:
            provider = self.get_provider()
        
        # Check env var
        model = os.environ.get('DEFAULT_MODEL') or self.env_vars.get('DEFAULT_MODEL')
        if model:
            return model
        
        return self.get('llm.model')
    
    def get_local_model_path(self) -> str:
        """Get path to local LLM model"""
        return str(self.project_root / self.get('local_model.path', './models/local_llm/best_model.pt'))
    
    def save_api_key(self, provider: str, api_key: str):
        """
        Save API key to .env file
        
        Args:
            provider: Provider name (openai, anthropic, gemini)
            api_key: The API key to save
        """
        env_path = self.project_root / '.env'
        
        key_mapping = {
            'openai': 'OPENAI_API_KEY',
            'anthropic': 'ANTHROPIC_API_KEY',
            'gemini': 'GEMINI_API_KEY',
            'github': 'GITHUB_TOKEN'
        }
        
        env_key = key_mapping.get(provider.lower(), f'{provider.upper()}_API_KEY')
        
        # Read existing content
        existing_lines = []
        key_exists = False
        
        if env_path.exists():
            with open(env_path, 'r') as f:
                for line in f:
                    if line.strip().startswith(env_key + '='):
                        existing_lines.append(f'{env_key}={api_key}\n')
                        key_exists = True
                    else:
                        existing_lines.append(line)
        
        # Add key if it doesn't exist
        if not key_exists:
            if existing_lines and not existing_lines[-1].endswith('\n'):
                existing_lines.append('\n')
            existing_lines.append(f'{env_key}={api_key}\n')
        
        # Write back
        with open(env_path, 'w') as f:
            f.writelines(existing_lines)
        
        # Update in-memory config
        self.env_vars[env_key] = api_key
        
        print(f"✅ API key saved to .env file")
    
    def setup_interactive(self):
        """Interactive setup for first-time configuration"""
        print("\n" + "="*60)
        print("🔧 LOGSAGE CONFIGURATION SETUP")
        print("="*60)
        
        # Check if .env exists
        env_path = self.project_root / '.env'
        
        if not env_path.exists():
            # Copy from example
            example_path = self.project_root / '.env.example'
            if example_path.exists():
                import shutil
                shutil.copy(example_path, env_path)
                print("📄 Created .env file from template")
        
        # Ask for provider
        print("\n📌 Select your LLM provider:")
        print("   1. Gemini (recommended - free tier available)")
        print("   2. OpenAI (GPT-4)")
        print("   3. Anthropic (Claude)")
        
        choice = input("\nEnter choice (1-3) [1]: ").strip() or '1'
        
        provider_map = {'1': 'gemini', '2': 'openai', '3': 'anthropic'}
        provider = provider_map.get(choice, 'gemini')
        
        # Ask for API key
        print(f"\n🔑 Enter your {provider.upper()} API key:")
        
        if provider == 'gemini':
            print("   Get one free at: https://makersuite.google.com/app/apikey")
        elif provider == 'openai':
            print("   Get one at: https://platform.openai.com/api-keys")
        elif provider == 'anthropic':
            print("   Get one at: https://console.anthropic.com/")
        
        api_key = input("\nAPI Key: ").strip()
        
        if api_key:
            self.save_api_key(provider, api_key)
            
            # Also save default provider
            self.env_vars['DEFAULT_LLM_PROVIDER'] = provider
            
            # Update .env with provider
            with open(env_path, 'a') as f:
                f.write(f'\nDEFAULT_LLM_PROVIDER={provider}\n')
        
        print("\n✅ Configuration complete!")
        print(f"   Provider: {provider}")
        print(f"   Config saved to: {env_path}")
        
        return provider, api_key
    
    def print_status(self):
        """Print current configuration status"""
        print("\n" + "="*60)
        print("📊 LOGSAGE CONFIGURATION STATUS")
        print("="*60)
        
        # API Keys
        print("\n🔑 API Keys:")
        for provider in ['gemini', 'openai', 'anthropic', 'github']:
            key = self.get_api_key(provider)
            if key:
                masked = key[:8] + '...' + key[-4:] if len(key) > 12 else '****'
                print(f"   ✅ {provider.upper()}: {masked}")
            else:
                print(f"   ❌ {provider.upper()}: Not configured")
        
        # Settings
        print("\n⚙️  Settings:")
        print(f"   Default provider: {self.get_provider()}")
        print(f"   Default model: {self.get_model() or 'auto'}")
        print(f"   Confidence threshold: {self.get('llm.confidence_threshold', 0.7)}")
        print(f"   Always verify: {self.get('llm.always_verify', False)}")
        
        # Paths
        print("\n📁 Paths:")
        print(f"   Local model: {self.get_local_model_path()}")
        print(f"   Training data: {self.get('paths.training_data', './training_data/logs')}")
        
        print("")


# Singleton instance
config = Config()


# Convenience functions
def get_api_key(provider: Optional[str] = None) -> Optional[str]:
    """Get API key for provider"""
    return config.get_api_key(provider)


def get_provider() -> str:
    """Get default provider"""
    return config.get_provider()


def get_model(provider: Optional[str] = None) -> Optional[str]:
    """Get model for provider"""
    return config.get_model(provider)


def setup():
    """Run interactive setup"""
    return config.setup_interactive()


# Run setup if executed directly
if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'setup':
        config.setup_interactive()
    else:
        config.print_status()
