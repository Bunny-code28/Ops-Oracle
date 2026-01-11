#!/usr/bin/env python3
"""
Log File Converter
==================
Converts text documents (.txt, .doc, .docx, .md, .csv, .json) to .log format
Automatically skips files already in .log format

Usage:
    python convert_to_log.py <input_path> [output_dir]
    
Examples:
    python convert_to_log.py logs_folder/
    python convert_to_log.py logs_folder/ converted_logs/
    python convert_to_log.py single_file.txt
"""

import os
import sys
import shutil
from pathlib import Path
from datetime import datetime

# Optional: For .docx support
try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

# Supported input formats
SUPPORTED_EXTENSIONS = {'.txt', '.text', '.md', '.csv', '.json', '.xml', '.yaml', '.yml'}
DOCX_EXTENSIONS = {'.doc', '.docx'}
SKIP_EXTENSION = '.log'


def convert_txt_to_log(input_path: str, output_path: str) -> bool:
    """Convert a plain text file to .log format"""
    try:
        with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return True
    except Exception as e:
        print(f"   ❌ Error converting {input_path}: {e}")
        return False


def convert_docx_to_log(input_path: str, output_path: str) -> bool:
    """Convert a .docx file to .log format"""
    if not DOCX_SUPPORT:
        print(f"   ⚠️ Skipping {input_path}: python-docx not installed")
        print(f"      Install with: pip install python-docx")
        return False
    
    try:
        doc = Document(input_path)
        content = '\n'.join([para.text for para in doc.paragraphs])
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return True
    except Exception as e:
        print(f"   ❌ Error converting {input_path}: {e}")
        return False


def convert_file(input_path: str, output_dir: str = None) -> dict:
    """
    Convert a single file to .log format
    
    Args:
        input_path: Path to input file
        output_dir: Optional output directory (default: same as input)
    
    Returns:
        dict with conversion result
    """
    input_path = Path(input_path)
    
    result = {
        'input': str(input_path),
        'output': None,
        'status': None,
        'message': ''
    }
    
    # Check if file exists
    if not input_path.exists():
        result['status'] = 'error'
        result['message'] = 'File not found'
        return result
    
    # Skip if already .log
    if input_path.suffix.lower() == SKIP_EXTENSION:
        result['status'] = 'skipped'
        result['message'] = 'Already .log format'
        return result
    
    # Check if supported format
    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS and ext not in DOCX_EXTENSIONS:
        result['status'] = 'skipped'
        result['message'] = f'Unsupported format: {ext}'
        return result
    
    # Determine output path
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{input_path.stem}.log"
    else:
        output_path = input_path.with_suffix('.log')
    
    result['output'] = str(output_path)
    
    # Convert based on file type
    if ext in DOCX_EXTENSIONS:
        success = convert_docx_to_log(str(input_path), str(output_path))
    else:
        success = convert_txt_to_log(str(input_path), str(output_path))
    
    if success:
        result['status'] = 'converted'
        result['message'] = 'Successfully converted'
    else:
        result['status'] = 'error'
        result['message'] = 'Conversion failed'
    
    return result


def convert_directory(input_dir: str, output_dir: str = None, recursive: bool = True) -> dict:
    """
    Convert all supported files in a directory to .log format
    
    Args:
        input_dir: Path to input directory
        output_dir: Optional output directory (default: same as input)
        recursive: Whether to process subdirectories
    
    Returns:
        dict with summary statistics
    """
    input_dir = Path(input_dir)
    
    if not input_dir.exists():
        print(f"❌ Directory not found: {input_dir}")
        return None
    
    stats = {
        'total': 0,
        'converted': 0,
        'skipped': 0,
        'errors': 0,
        'files': []
    }
    
    # Get all files
    if recursive:
        files = list(input_dir.rglob('*'))
    else:
        files = list(input_dir.glob('*'))
    
    # Filter to only files (not directories)
    files = [f for f in files if f.is_file()]
    
    print(f"\n📁 Processing directory: {input_dir}")
    print(f"   Found {len(files)} files")
    print("-" * 50)
    
    for file_path in files:
        stats['total'] += 1
        
        # Determine output directory (preserve structure if recursive)
        if output_dir:
            rel_path = file_path.relative_to(input_dir)
            file_output_dir = Path(output_dir) / rel_path.parent
        else:
            file_output_dir = None
        
        result = convert_file(str(file_path), str(file_output_dir) if file_output_dir else None)
        stats['files'].append(result)
        
        # Update counters and print status
        if result['status'] == 'converted':
            stats['converted'] += 1
            print(f"   ✅ {file_path.name} → {Path(result['output']).name}")
        elif result['status'] == 'skipped':
            stats['skipped'] += 1
            print(f"   ⏭️  {file_path.name} ({result['message']})")
        else:
            stats['errors'] += 1
            print(f"   ❌ {file_path.name} ({result['message']})")
    
    return stats


def print_summary(stats: dict):
    """Print conversion summary"""
    print("\n" + "=" * 50)
    print("📊 CONVERSION SUMMARY")
    print("=" * 50)
    print(f"   Total files:    {stats['total']}")
    print(f"   ✅ Converted:   {stats['converted']}")
    print(f"   ⏭️  Skipped:     {stats['skipped']}")
    print(f"   ❌ Errors:      {stats['errors']}")
    print("=" * 50)


def main():
    """Main entry point"""
    print("\n" + "=" * 50)
    print("📄 LOG FILE CONVERTER")
    print("=" * 50)
    
    # Parse arguments
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nSupported input formats:")
        print(f"   Text: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        print(f"   Word: {', '.join(sorted(DOCX_EXTENSIONS))} {'✅' if DOCX_SUPPORT else '❌ (install python-docx)'}")
        print(f"\nSkipped format: {SKIP_EXTENSION}")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    input_path = Path(input_path)
    
    if input_path.is_file():
        # Single file conversion
        print(f"\n📄 Converting single file: {input_path}")
        result = convert_file(str(input_path), output_dir)
        
        if result['status'] == 'converted':
            print(f"   ✅ Converted: {result['output']}")
        elif result['status'] == 'skipped':
            print(f"   ⏭️  Skipped: {result['message']}")
        else:
            print(f"   ❌ Error: {result['message']}")
            
    elif input_path.is_dir():
        # Directory conversion
        stats = convert_directory(str(input_path), output_dir)
        if stats:
            print_summary(stats)
    else:
        print(f"❌ Path not found: {input_path}")
        sys.exit(1)
    
    print("\n✨ Done!")


if __name__ == "__main__":
    main()