
"""
LogSage - AI-Powered CI/CD Pipeline Failure Detection and Remediation

A two-stage LLM-based system for:
1. Stage 1: Local LLM (custom transformer) for fast error detection
2. Stage 2: External LLM (GPT/Claude/Gemini) for verification and remediation

Usage:
    python main.py setup                    # First time setup (configure API keys)
    python main.py analyze <log_file>       # Analyze a log file
    python main.py train                    # Train local LLM
    python main.py download                 # Download training logs
    python main.py interactive              # Interactive mode
    python main.py status                   # Show system status
"""

import os
import sys
import argparse
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import config
from config import config, get_api_key, get_provider, get_model


def cmd_analyze(args):
    """Run analysis on a log file"""
    from two_stage_analyzer import TwoStageAnalyzer, AnalysisStage
    
    # Determine analysis mode
    if args.local_only:
        mode = AnalysisStage.LOCAL_ONLY
    elif args.external_only:
        mode = AnalysisStage.EXTERNAL_ONLY
    else:
        mode = AnalysisStage.TWO_STAGE
    
    # Get provider from args or config
    provider = args.provider or get_provider()
    
    # Get API key from args, config, or environment
    api_key = args.api_key or get_api_key(provider)
    
    # Get model from args or config
    model = args.model or get_model(provider)
    
    # Check if API key is needed and available
    if mode != AnalysisStage.LOCAL_ONLY and not api_key:
        print("\n⚠️  No API key found for external LLM!")
        print("   Run 'python main.py setup' to configure your API key")
        print("   Or use --local-only to skip external verification")
        print("   Or pass --api-key YOUR_KEY")
        return None
    
    # Get local model path from args or config
    local_model_path = args.local_model
    if not os.path.exists(local_model_path):
        local_model_path = config.get_local_model_path()
    
    # Initialize analyzer
    analyzer = TwoStageAnalyzer(
        local_model_path=local_model_path,
        external_llm_provider=provider,
        external_api_key=api_key,
        external_model=model,
        confidence_threshold=args.threshold or config.get('llm.confidence_threshold', 0.7),
        always_verify=args.always_verify or config.get('llm.always_verify', False)
    )
    
    # Run analysis
    result = analyzer.analyze_file(args.log_file, mode=mode)
    
    # Generate and save report
    report = analyzer.generate_report(result)
    
    if args.output:
        with open(args.output, 'w') as f:
            f.write(report)
        print(f"\n📄 Report saved to: {args.output}")
    else:
        print("\n" + report)
    
    return result


def cmd_train(args):
    """Train the local LLM model"""
    from local_llm import train_local_llm
    
    print("\n" + "="*80)
    print("🧠 LOGSAGE LOCAL LLM TRAINING")
    print("="*80)
    
    model, tokenizer, history = train_local_llm(
        logs_folder=args.logs_folder,
        output_dir=args.output_dir,
        config=args.config,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_synthetic=not args.no_synthetic,
        synthetic_samples=args.synthetic_samples
    )
    
    print(f"\n✅ Training complete!")
    print(f"   Model saved to: {args.output_dir}")
    
    return history


def cmd_download(args):
    """Download logs from GitHub Actions"""
    from rag_modules import GitHubLogsDownloader
    from rag_modules.download_public_logs import PublicRepoLogCollector
    
    print("\n" + "="*80)
    print("📥 DOWNLOADING CI/CD LOGS")
    print("="*80)
    
    if args.repo:
        # Download from specific repo
        owner, repo = args.repo.split('/')
        
        downloader = GitHubLogsDownloader(github_token=args.token)
        logs = downloader.download_failed_logs(owner, repo, limit=args.limit)
    else:
        # Download from public repos
        collector = PublicRepoLogCollector(output_dir=args.output_dir)
        logs = collector.collect_all_failed_logs(
            max_per_repo=args.limit,
            days_back=args.days
        )
    
    print(f"\n✅ Downloaded {len(logs)} log files")
    return logs


def cmd_interactive(args):
    """Run interactive mode"""
    print("\n" + "="*80)
    print("🔮 LOGSAGE INTERACTIVE MODE")
    print("="*80)
    
    
    provider = args.provider or get_provider()
    api_key = args.api_key or get_api_key(provider)
    
    if not api_key:
        print("\n⚠️  No API key configured!")
        setup_choice = input("Would you like to set up now? (y/n): ").strip().lower()
        if setup_choice == 'y':
            provider, api_key = config.setup_interactive()
        else:
            print("Continuing without external LLM...")
    
    from two_stage_analyzer import TwoStageAnalyzer, AnalysisStage
    
    # Check for local model
    local_model_path = config.get_local_model_path()
    if not os.path.exists(local_model_path):
        print("\n⚠️ Local model not found. Run 'python main.py train' first.")
        print("   Continuing with external LLM only mode.\n")
        local_model_path = None
    
    analyzer = TwoStageAnalyzer(
        local_model_path=local_model_path,
        external_llm_provider=provider,
        external_api_key=api_key,
        always_verify=True
    )
    
    print("\n📋 Available commands:")
    print("   analyze <path>  - Analyze a log file")
    print("   mode <mode>     - Set mode (local_only, external_only, two_stage)")
    print("   config          - Show current configuration")
    print("   help            - Show this help")
    print("   quit            - Exit")
    print("")
    
    current_mode = AnalysisStage.TWO_STAGE
    
    while True:
        try:
            user_input = input("\n🔍 LogSage> ").strip()
            
            if not user_input:
                continue
            
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            
            if cmd == 'quit' or cmd == 'exit':
                print("👋 Goodbye!")
                break
            
            elif cmd == 'help':
                print("\n📋 Commands:")
                print("   analyze <path>  - Analyze a log file")
                print("   mode <mode>     - Set mode (local_only, external_only, two_stage)")
                print("   config          - Show current configuration")
                print("   quit            - Exit")
            
            elif cmd == 'config':
                config.print_status()
            
            elif cmd == 'mode':
                if len(parts) > 1:
                    mode_str = parts[1].lower()
                    try:
                        current_mode = AnalysisStage(mode_str)
                        print(f"   Mode set to: {current_mode.value}")
                    except ValueError:
                        print(f"   ❌ Invalid mode. Choose: local_only, external_only, two_stage")
                else:
                    print(f"   Current mode: {current_mode.value}")
            
            elif cmd == 'analyze':
                if len(parts) > 1:
                    log_path = parts[1]
                    if os.path.exists(log_path):
                        result = analyzer.analyze_file(log_path, mode=current_mode)
                        report = analyzer.generate_report(result)
                        print(report)
                    else:
                        print(f"   ❌ File not found: {log_path}")
                else:
                    print("   ❌ Please specify a log file path")
            
            else:
                # Try as a file path
                if os.path.exists(user_input):
                    result = analyzer.analyze_file(user_input, mode=current_mode)
                    report = analyzer.generate_report(result)
                    print(report)
                else:
                    print(f"   ❌ Unknown command or file not found: {user_input}")
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"   ❌ Error: {e}")


def cmd_status(args):
    """Show system status"""
    print("\n" + "="*80)
    print("📊 LOGSAGE SYSTEM STATUS")
    print("="*80)
    
    # Show config status
    config.print_status()
    
    # Check local model
    local_model_path = config.get_local_model_path()
    print(f"🧠 Local LLM Model:")
    if os.path.exists(local_model_path):
        size_mb = os.path.getsize(local_model_path) / (1024 * 1024)
        print(f"   ✅ Found: {local_model_path}")
        print(f"   📦 Size: {size_mb:.2f} MB")
    else:
        print(f"   ❌ Not found. Run 'python main.py train' to create.")
    
    # Check tokenizer
    tokenizer_path = os.path.join(os.path.dirname(local_model_path), "tokenizer.json")
    print(f"\n📝 Tokenizer:")
    if os.path.exists(tokenizer_path):
        print(f"   ✅ Found: {tokenizer_path}")
    else:
        print(f"   ❌ Not found")
    
    # Check RAG index
    rag_index_path = "./models/rag_index.faiss"
    kb_path = "./models/knowledge_base.pkl"
    print(f"\n📚 RAG Knowledge Base:")
    if os.path.exists(rag_index_path) and os.path.exists(kb_path):
        print(f"   ✅ Index found: {rag_index_path}")
        print(f"   ✅ KB found: {kb_path}")
    else:
        print(f"   ❌ Not initialized. Train with logs to build.")
    
    # Check training data
    training_dir = config.get('paths.training_data', './training_data')
    print(f"\n📁 Training Data:")
    if os.path.exists(training_dir):
        log_count = sum(1 for root, dirs, files in os.walk(training_dir) 
                       for f in files if f.endswith('.log'))
        print(f"   📂 Directory: {training_dir}")
        print(f"   📄 Log files: {log_count}")
    else:
        print(f"   ❌ No training data found")
    
    print("\n" + "="*80)


def cmd_kb(args):
    """Manage RAG Knowledge Base"""
    from rag_modules.solution_kb import SolutionKnowledgeBase, COMMON_SOLUTIONS
    
    kb = SolutionKnowledgeBase()
    
    if args.action == 'stats':
        print("\n" + "="*60)
        print("📚 LOGSAGE KNOWLEDGE BASE STATISTICS")
        print("="*60)
        
        stats = kb.get_stats()
        print(f"\n   Total Solutions: {stats['total_solutions']}")
        print(f"   Built-in Solutions: {stats['builtin_solutions']}")
        print(f"   Custom Solutions: {stats['custom_solutions']}")
        print(f"\n   Error Types Covered:")
        for et in stats['error_types']:
            count = sum(1 for s in kb.solutions if s['error_type'] == et)
            print(f"      • {et}: {count} solutions")
        print()
    
    elif args.action == 'search':
        if not args.query:
            print("❌ Please provide a search query with --query or -q")
            print("   Example: python main.py kb search -q 'npm peer dependency'")
            return
        
        print(f"\n🔍 Searching Knowledge Base for: '{args.query}'")
        print("-"*50)
        
        matches = kb.search(args.query, error_type=args.error_type, top_k=5)
        
        if not matches:
            print("   No matching solutions found.")
            return
        
        for i, match in enumerate(matches, 1):
            solution = match['solution']
            print(f"\n📋 Result {i} (Confidence: {match['confidence']:.0%})")
            print(f"   Error Type: {solution['error_type']}")
            print(f"   Root Cause: {solution['root_cause']}")
            print(f"   Matched Patterns: {', '.join(match['matched_patterns'][:3])}")
            print(f"\n   Remediation Steps:")
            for step in solution.get('remediation_steps', [])[:3]:
                print(f"      {step['step']}. {step['action']}")
                if step.get('command'):
                    print(f"         $ {step['command']}")
    
    elif args.action == 'list':
        print("\n" + "="*60)
        print("📚 ALL SOLUTIONS IN KNOWLEDGE BASE")
        print("="*60)
        
        # Group by error type
        by_type = {}
        for s in kb.solutions:
            et = s['error_type']
            if et not in by_type:
                by_type[et] = []
            by_type[et].append(s)
        
        for error_type, solutions in sorted(by_type.items()):
            print(f"\n🔹 {error_type.upper()} ({len(solutions)} solutions)")
            for s in solutions:
                source = s.get('source', 'builtin')
                marker = "📌" if source == 'user_added' else "📄"
                print(f"   {marker} {s['root_cause'][:60]}...")
    
    elif args.action == 'add':
        print("\n📝 Interactive Solution Addition")
        print("-"*40)
        print("This will add a new solution to the knowledge base.\n")
        
        error_type = input("Error type (e.g., dependency_error): ").strip()
        root_cause = input("Root cause description: ").strip()
        pattern = input("Error pattern to match: ").strip()
        
        remediation = []
        print("\nEnter remediation steps (empty line to finish):")
        step_num = 1
        while True:
            step = input(f"  Step {step_num}: ").strip()
            if not step:
                break
            cmd = input(f"  Command (optional): ").strip()
            remediation.append({
                'step': step_num,
                'action': step,
                'command': cmd or None,
                'explanation': ''
            })
            step_num += 1
        
        if error_type and root_cause and pattern and remediation:
            kb.add_solution(
                error_type=error_type,
                error_patterns=[pattern],
                keywords=error_type.split('_'),
                root_cause=root_cause,
                remediation_steps=remediation
            )
            print("\n✅ Solution added successfully!")
        else:
            print("\n❌ Missing required fields. Solution not added.")


def cmd_setup(args):
    """Run interactive setup"""
    config.setup_interactive()


def main():
    parser = argparse.ArgumentParser(
        description='LogSage - AI-Powered CI/CD Pipeline Failure Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # First time setup - configure your API key (only needed once)
  python main.py setup

  # Analyze a log file (uses API key from config)
  python main.py analyze failed_build.log

  # Use local model only (faster, no API needed)
  python main.py analyze failed_build.log --local-only

  # Train the local LLM model
  python main.py train --logs-folder ./training_data/logs

  # Download logs from GitHub
  python main.py download --repo facebook/react --limit 10

  # Check system status and configuration
  python main.py status

  # Interactive mode
  python main.py interactive
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # ===== Setup command =====
    setup_parser = subparsers.add_parser('setup', help='Configure API keys and settings')
    
    # ===== Analyze command =====
    analyze_parser = subparsers.add_parser('analyze', help='Analyze a log file')
    analyze_parser.add_argument('log_file', help='Path to log file')
    analyze_parser.add_argument('--local-model', type=str, 
                               default='./models/local_llm/best_model.pt',
                               help='Path to local LLM model')
    analyze_parser.add_argument('--provider', type=str, default=None,
                               choices=['openai', 'anthropic', 'gemini'],
                               help='External LLM provider (default: from .env)')
    analyze_parser.add_argument('--api-key', type=str, help='API key for external LLM')
    analyze_parser.add_argument('--model', type=str, help='Specific model name')
    analyze_parser.add_argument('--threshold', type=float, default=0.7,
                               help='Confidence threshold for Stage 2')
    analyze_parser.add_argument('--always-verify', action='store_true',
                               help='Always run Stage 2 verification')
    analyze_parser.add_argument('--local-only', action='store_true',
                               help='Use only local LLM (no API calls)')
    analyze_parser.add_argument('--external-only', action='store_true',
                               help='Use only external LLM')
    analyze_parser.add_argument('--output', '-o', type=str,
                               help='Output file for report')
    
    # ===== Train command =====
    train_parser = subparsers.add_parser('train', help='Train local LLM')
    train_parser.add_argument('--logs-folder', type=str, 
                             default='./training_data/logs',
                             help='Folder containing training logs')
    train_parser.add_argument('--output-dir', type=str,
                             default='./models/local_llm',
                             help='Output directory for model')
    train_parser.add_argument('--config', type=str, default='medium',
                             choices=['small', 'medium', 'large'],
                             help='Model size configuration')
    train_parser.add_argument('--epochs', type=int, default=10,
                             help='Number of training epochs')
    train_parser.add_argument('--batch-size', type=int, default=8,
                             help='Training batch size')
    train_parser.add_argument('--lr', type=float, default=1e-4,
                             help='Learning rate')
    train_parser.add_argument('--no-synthetic', action='store_true',
                             help='Do not use synthetic training data')
    train_parser.add_argument('--synthetic-samples', type=int, default=2000,
                             help='Number of synthetic samples')
    
    # ===== Download command =====
    download_parser = subparsers.add_parser('download', help='Download logs from GitHub')
    download_parser.add_argument('--repo', type=str, 
                                help='Repository (owner/repo format)')
    download_parser.add_argument('--token', type=str,
                                help='GitHub token (optional)')
    download_parser.add_argument('--limit', type=int, default=10,
                                help='Max logs to download')
    download_parser.add_argument('--days', type=int, default=7,
                                help='Days to look back')
    download_parser.add_argument('--output-dir', type=str,
                                default='./github_failed_logs',
                                help='Output directory')
    
    # ===== Interactive command =====
    interactive_parser = subparsers.add_parser('interactive', 
                                               help='Run interactive mode')
    interactive_parser.add_argument('--provider', type=str, default=None,
                                   choices=['openai', 'anthropic', 'gemini'])
    interactive_parser.add_argument('--api-key', type=str)
    
    # ===== Status command =====
    status_parser = subparsers.add_parser('status', help='Show system status')
    
    # ===== Knowledge Base command =====
    kb_parser = subparsers.add_parser('kb', help='Manage RAG Knowledge Base')
    kb_parser.add_argument('action', nargs='?', default='stats',
                          choices=['stats', 'search', 'add', 'list'],
                          help='KB action (default: stats)')
    kb_parser.add_argument('--query', '-q', type=str,
                          help='Search query for KB')
    kb_parser.add_argument('--error-type', type=str,
                          help='Filter by error type')
    
    args = parser.parse_args()
    
    if args.command == 'setup':
        cmd_setup(args)
    elif args.command == 'analyze':
        cmd_analyze(args)
    elif args.command == 'train':
        cmd_train(args)
    elif args.command == 'download':
        cmd_download(args)
    elif args.command == 'interactive':
        cmd_interactive(args)
    elif args.command == 'status':
        cmd_status(args)
    elif args.command == 'kb':
        cmd_kb(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
