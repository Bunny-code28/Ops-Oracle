
import os
import json
import time
import torch
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
from enum import Enum

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from local_llm.model_architecture import LogErrorDetectorLLM, LogErrorDetectorConfig
from local_llm.tokenizer_utils import LogTokenizer


class AnalysisStage(Enum):
    LOCAL_ONLY = "local_only"
    EXTERNAL_ONLY = "external_only"
    TWO_STAGE = "two_stage"


@dataclass
class Stage1Result:
    """Results from Local LLM analysis"""
    error_lines: List[Dict]
    error_type: str
    error_type_confidence: float
    severity: str
    overall_confidence: float
    processing_time: float
    raw_predictions: Dict


@dataclass
class Stage2Result:
    """Results from External LLM analysis"""
    verified_errors: List[Dict]
    root_causes: List[str]
    analysis_details: List[Dict]
    remediation_suggestions: List[str]
    verification_status: str  # 'confirmed', 'modified', 'rejected', 'rag_matched', 'external_verified'
    processing_time: float
    corrected_error_type: Optional[str] = None
    corrected_severity: Optional[str] = None


@dataclass
class TwoStageResult:
    """Combined results from both stages"""
    stage1: Stage1Result
    stage2: Optional[Stage2Result]
    final_errors: List[Dict]
    final_root_causes: List[str]
    final_severity: str
    confidence_score: float
    total_processing_time: float
    analysis_mode: str


class TwoStageAnalyzer:
    
    
    def __init__(
        self,
        local_model_path: Optional[str] = None,
        external_llm_provider: str = 'anthropic',
        external_api_key: Optional[str] = None,
        external_model: Optional[str] = None,
        confidence_threshold: float = 0.7,
        always_verify: bool = False,
        device: Optional[str] = None,
        use_rag: bool = True,
        rag_threshold: float = 0.5 
    ):
        self.api_key = external_api_key
        self.confidence_threshold = confidence_threshold
        self.always_verify = always_verify
        self.use_rag = use_rag
        self.rag_threshold = rag_threshold
        self.external_llm_provider = external_llm_provider
        
        # Setup device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load local model (Stage 1)
        self.local_model = None
        self.tokenizer = None
        self.local_model_loaded = False
        
        if local_model_path and os.path.exists(local_model_path):
            self._load_local_model(local_model_path)
        
        # Setup RAG Knowledge Base
        self.solution_kb = None
        if use_rag:
            try:
                from rag_modules.solution_kb import SolutionKnowledgeBase
                self.solution_kb = SolutionKnowledgeBase()
                print(f"   📚 RAG Knowledge Base: ✅ Loaded ({self.solution_kb.get_stats()['total_solutions']} solutions)")
            except Exception as e:
                print(f"   📚 RAG Knowledge Base: ⚠️ Not available ({e})")
                self.solution_kb = None
        
        # Setup external LLM (Stage 2)
        self.external_analyzer = None
        self.external_llm_ready = False
        
        if external_api_key:
            self._setup_external_llm(external_llm_provider, external_api_key, external_model)
        
        print(f"\n🔧 TwoStageAnalyzer initialized:")
        print(f"   Local LLM: {'✅ Loaded' if self.local_model_loaded else '❌ Not loaded'}")
        print(f"   RAG KB: {'✅ Ready' if self.solution_kb else '❌ Not loaded'}")
        print(f"   External LLM: {'✅ Ready' if self.external_llm_ready else '❌ Not configured'}")
        print(f"   Device: {self.device}")
        print(f"   Confidence threshold: {self.confidence_threshold}")
        print(f"   RAG threshold: {self.rag_threshold}")
    
    def _load_local_model(self, model_path: str):
        """Load the trained local LLM"""
        try:
            model_dir = os.path.dirname(model_path)
            
            # Load tokenizer
            tokenizer_path = os.path.join(model_dir, "tokenizer.json")
            if os.path.exists(tokenizer_path):
                self.tokenizer = LogTokenizer.load(tokenizer_path)
            else:
                print("   ⚠️ Tokenizer not found, creating default")
                self.tokenizer = LogTokenizer(vocab_size=16000)
            
            # Load config
            config_path = os.path.join(model_dir, "config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config_dict = json.load(f)
                config = LogErrorDetectorConfig.from_dict(config_dict)
            else:
                config = LogErrorDetectorConfig.medium()
            
            # Create and load model
            self.local_model = LogErrorDetectorLLM(**config.to_dict())
            
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            self.local_model.load_state_dict(checkpoint['model_state_dict'])
            self.local_model.to(self.device)
            self.local_model.eval()
            
            self.local_model_loaded = True
            print(f"   ✅ Local model loaded from: {model_path}")
            
        except Exception as e:
            print(f"   ❌ Failed to load local model: {e}")
            self.local_model_loaded = False
    
    def _setup_external_llm(self, provider: str, api_key: str, model: Optional[str]):
        """Setup external LLM for Stage 2"""
        try:
            # Import the existing LogAnalyzer
            from core_modules.llm_analyzer import LogAnalyzer
            
            self.external_analyzer = LogAnalyzer(
                llm_provider=provider,
                api_key=api_key,
                model=model
            )
            self.external_llm_ready = True
            print(f"   ✅ External LLM ready: {provider}")
            
        except Exception as e:
            print(f"   ❌ Failed to setup external LLM: {e}")
            self.external_llm_ready = False
    
    def analyze(
        self,
        log_content: str,
        mode: AnalysisStage = AnalysisStage.TWO_STAGE,
        log_path: Optional[str] = None
    ) -> TwoStageResult:
       
        start_time = time.time()
        
        print("\n" + "="*80)
        print("🔍 LOGSAGE TWO-STAGE ANALYSIS")
        print("="*80)
        print(f"   Mode: {mode.value}")
        if log_path:
            print(f"   Log file: {log_path}")
        print(f"   Log size: {len(log_content):,} characters")
        print("-"*80)
        
        stage1_result = None
        stage2_result = None
        rag_result = None
        rag_used = False
        stage2_ran = False
        
       
        if mode in [AnalysisStage.LOCAL_ONLY, AnalysisStage.TWO_STAGE]:
            if self.local_model_loaded:
                print("\n🧠 STAGE 1: Local LLM Analysis")
                print("-"*40)
                stage1_result = self._run_stage1(log_content)
                
                print(f"   ⏱️  Processing time: {stage1_result.processing_time:.2f}s")
                print(f"   🎯 Error type: {stage1_result.error_type}")
                print(f"   📊 Confidence: {stage1_result.overall_confidence:.2%}")
                print(f"   🔴 Severity: {stage1_result.severity}")
                print(f"   📍 Error lines found: {len(stage1_result.error_lines)}")
                
                
                if stage1_result.error_lines:
                    print(f"\n   🔍 Top Error Lines:")
                    for err in stage1_result.error_lines[:5]:  
                        line_num = err['line_index'] + 1  
                        prob = err['error_probability'] * 100
                        preview = err['content_preview'][:60]
                        if len(err['content_preview']) > 60:
                            preview += "..."
                        print(f"      Line {line_num:4d} ({prob:5.1f}%): {preview}")
            else:
                print("\n⚠️ Local model not loaded, skipping Stage 1")
        
       
        stage1_confident = False
        if stage1_result:
            stage1_confident = stage1_result.overall_confidence >= self.confidence_threshold
            
            print(f"\n📊 Stage 1 Confidence Check")
            print("-"*40)
            if stage1_confident:
                print(f"   ✅ Confidence {stage1_result.overall_confidence:.2%} >= {self.confidence_threshold:.0%} threshold")
                print(f"   → Checking RAG Knowledge Base for solution...")
            else:
                print(f"   ⚠️ Confidence {stage1_result.overall_confidence:.2%} < {self.confidence_threshold:.0%} threshold")
                print(f"   → Stage 2 External LLM verification required")
        
        
        if stage1_confident and self.solution_kb and stage1_result:
            print("\n📚 RAG Knowledge Base Search")
            print("-"*40)
            
            
            matches = self.solution_kb.search(
                log_content, 
                error_type=stage1_result.error_type,
                top_k=3
            )
            
            if matches and matches[0]['confidence'] >= self.rag_threshold:
                best_match = matches[0]
                rag_used = True
                
                print(f"   ✅ Found matching solution in knowledge base!")
                print(f"   🎯 Confidence: {best_match['confidence']:.0%}")
                print(f"   📝 Matched patterns: {', '.join(best_match['matched_patterns'][:3])}")
                
                # Create Stage2Result from RAG
                solution = best_match['solution']
                
                # Format remediation steps
                remediation_steps = []
                for step in solution.get('remediation_steps', []):
                    step_text = step['action']
                    if step.get('command'):
                        step_text += f"\n      Command: {step['command']}"
                    remediation_steps.append(step_text)
                
                rag_result = Stage2Result(
                    verified_errors=[{
                        'type': solution['error_type'],
                        'description': solution['root_cause']
                    }],
                    root_causes=[solution['root_cause']],
                    analysis_details=[{
                        'source': 'RAG Knowledge Base',
                        'confidence': best_match['confidence'],
                        'matched_patterns': best_match['matched_patterns']
                    }],
                    remediation_suggestions=remediation_steps,
                    verification_status='rag_matched',
                    processing_time=0.01  # RAG is instant
                )
                
                print(f"\n   🎯 Root Cause: {solution['root_cause']}")
                print(f"\n   📋 Remediation Steps from Knowledge Base:")
                for i, step in enumerate(solution.get('remediation_steps', [])[:5], 1):
                    print(f"      {i}. {step['action']}")
                    if step.get('command'):
                        print(f"         $ {step['command']}")
                
                if solution.get('prevention'):
                    print(f"\n   🛡️ Prevention: {solution['prevention']}")
                
                stage2_result = rag_result
                
            else:
                print(f"   ⚠️ No matching solution found in knowledge base")
                if matches:
                    print(f"   (Best match confidence: {matches[0]['confidence']:.0%}, threshold: {self.rag_threshold:.0%})")
                print(f"   → Stage 2 External LLM verification required")
        
        # ════════════════════════════════════════════════════════════════════
        # STAGE 2: External LLM - Required when:
        # 1. Stage 1 confidence < threshold (model unsure)
        # 2. No RAG match found (new problem)
        # 3. Mode is external_only
        # 4. Always verify flag is set
        # ════════════════════════════════════════════════════════════════════
        needs_stage2 = (
            mode == AnalysisStage.EXTERNAL_ONLY or
            self.always_verify or
            not stage1_confident or  # Stage 1 not confident enough
            (stage1_confident and not rag_used)  # Stage 1 confident but no RAG match
        )
        
        if needs_stage2 and self.external_llm_ready and not rag_used:
            stage2_ran = True
            print("\n🤖 STAGE 2: External LLM Verification")
            print("-"*40)
            
            # Explain why Stage 2 was triggered
            if not stage1_confident and stage1_result:
                print(f"   ℹ️  Reason: Stage 1 confidence ({stage1_result.overall_confidence:.2%}) below threshold ({self.confidence_threshold:.0%})")
            elif stage1_confident and not rag_used:
                print(f"   ℹ️  Reason: No matching solution in RAG Knowledge Base")
            elif self.always_verify:
                print(f"   ℹ️  Reason: Always verify mode enabled")
            elif mode == AnalysisStage.EXTERNAL_ONLY:
                print(f"   ℹ️  Reason: External only mode")
            
            print(f"   🔄 Verifying Stage 1 analysis with External LLM...")
            
            stage2_result = self._run_stage2_with_verification(log_content, stage1_result)
            
            print(f"\n   ⏱️  Processing time: {stage2_result.processing_time:.2f}s")
            print(f"   ✅ Verification status: {stage2_result.verification_status}")
            
            # Show if Stage 1 was corrected
            if stage2_result.corrected_error_type and stage1_result:
                if stage2_result.corrected_error_type != stage1_result.error_type:
                    print(f"   ⚡ Error type corrected: {stage1_result.error_type} → {stage2_result.corrected_error_type}")
            
            if stage2_result.root_causes:
                print(f"\n   🎯 Root Causes Identified:")
                for i, cause in enumerate(stage2_result.root_causes[:3], 1):
                    print(f"      {i}. {cause}")
            
            if stage2_result.remediation_suggestions:
                print(f"\n   📋 Remediation Steps:")
                for i, step in enumerate(stage2_result.remediation_suggestions[:5], 1):
                    lines = step.split('\n')
                    print(f"      {i}. {lines[0]}")
                    for line in lines[1:]:
                        print(f"         {line}")
            
            
            if stage2_result.root_causes and self.solution_kb:
                print(f"\n💾 Auto-saving solution to RAG Knowledge Base...")
                self._auto_save_to_rag(
                    log_content=log_content,
                    stage1_result=stage1_result,
                    stage2_result=stage2_result
                )
        
        elif needs_stage2 and not self.external_llm_ready:
            print("\n⚠️ Stage 2 required but External LLM not configured")
            print("   Please configure API key for external LLM (Anthropic/Gemini/OpenAI)")
        
       
        total_time = time.time() - start_time
        
        final_result = self._combine_results(
            stage1_result,
            stage2_result,
            total_time,
            mode.value
        )
        
        # ════════════════════════════════════════════════════════════════════
        # PRINT SUMMARY
        # ════════════════════════════════════════════════════════════════════
        print("\n" + "="*80)
        print("📊 ANALYSIS SUMMARY")
        print("="*80)
        print(f"   Final severity: {final_result.final_severity}")
        print(f"   Confidence score: {final_result.confidence_score:.2%}")
        print(f"   Total errors: {len(final_result.final_errors)}")
        print(f"   Root causes: {len(final_result.final_root_causes)}")
        print(f"   Total time: {total_time:.2f}s")
        
        
        if rag_used:
            print(f"   Solution source: 📚 RAG Knowledge Base")
        elif stage2_ran:
            print(f"   Solution source: 🤖 External LLM (saved to RAG)")
        else:
            print(f"   Solution source: 🧠 Local LLM only")
        
        if final_result.final_root_causes:
            print("\n   Root Causes:")
            for i, cause in enumerate(final_result.final_root_causes[:5], 1):
                print(f"      {i}. {cause}")
        
        return final_result
    
    def _run_stage2_with_verification(
        self,
        log_content: str,
        stage1_result: Optional[Stage1Result]
    ) -> Stage2Result:
        """
        Run Stage 2: External LLM Verification with detailed analysis
        
        This method sends the log to external LLM along with Stage 1 results
        for verification and detailed remediation.
        """
        start_time = time.time()
        
        # Build verification prompt
        stage1_context = ""
        if stage1_result:
            stage1_context = f"""
## Stage 1 Analysis (Local LLM) - VERIFY THIS:
- Predicted Error Type: {stage1_result.error_type}
- Confidence: {stage1_result.error_type_confidence:.2%}
- Severity: {stage1_result.severity}
- Overall Confidence: {stage1_result.overall_confidence:.2%}

Top suspected error locations:
"""
            for i, err in enumerate(stage1_result.error_lines[:5], 1):
                stage1_context += f"  {i}. Line {err['line_index'] + 1}: {err['content_preview'][:80]}...\n"
        
        verification_prompt = f"""You are an expert CI/CD and DevOps engineer. Analyze this log and verify the Stage 1 analysis.

{stage1_context}

## Log Content:
```
{log_content[:12000]}
```

## Your Tasks:
1. VERIFY if Stage 1's error type classification is correct
2. If incorrect, provide the CORRECT error type
3. Identify the TRUE root cause
4. Provide detailed, actionable remediation steps

## Respond in this EXACT JSON format:
{{
    "stage1_verification": {{
        "is_correct": true/false,
        "corrected_error_type": "correct_error_type_if_wrong",
        "corrected_severity": "error|warning|critical",
        "explanation": "Why Stage 1 was correct/incorrect"
    }},
    "root_causes": [
        "Primary root cause description",
        "Secondary root cause (if any)"
    ],
    "error_analysis": [
        {{
            "line_numbers": [7, 8, 9],
            "error_type": "specific_error_type",
            "description": "What this error means"
        }}
    ],
    "remediation_steps": [
        {{
            "step": 1,
            "action": "Description of what to do",
            "command": "optional shell command"
        }},
        {{
            "step": 2,
            "action": "Next step",
            "command": "optional command"
        }}
    ],
    "prevention": "How to prevent this error in the future"
}}
"""
        
        try:
            # Call external LLM based on provider
            if self.external_llm_provider == 'anthropic':
                response = self._call_anthropic(verification_prompt)
            elif self.external_llm_provider == 'gemini':
                response = self._call_gemini(verification_prompt)
            else:
                # Use existing analyzer as fallback
                response = self._call_via_analyzer(log_content, stage1_result)
            
            processing_time = time.time() - start_time
            
            # Parse JSON response
            import re
            json_match = re.search(r'\{[\s\S]*\}', response)
            
            if json_match:
                try:
                    result = json.loads(json_match.group())
                    
                    # Extract verification info
                    verification = result.get('stage1_verification', {})
                    is_correct = verification.get('is_correct', True)
                    corrected_type = verification.get('corrected_error_type')
                    corrected_severity = verification.get('corrected_severity')
                    
                    # Determine verification status
                    if is_correct:
                        status = 'confirmed'
                    elif corrected_type:
                        status = 'corrected'
                    else:
                        status = 'modified'
                    
                    # Format remediation steps
                    remediation = []
                    for step in result.get('remediation_steps', []):
                        step_text = step.get('action', str(step))
                        if step.get('command'):
                            step_text += f"\n      Command: {step['command']}"
                        remediation.append(step_text)
                    
                    # Add prevention as last step
                    if result.get('prevention'):
                        remediation.append(f"Prevention: {result['prevention']}")
                    
                    return Stage2Result(
                        verified_errors=result.get('error_analysis', []),
                        root_causes=result.get('root_causes', []),
                        analysis_details=[{
                            'source': 'External LLM',
                            'verification': verification,
                            'provider': self.external_llm_provider
                        }],
                        remediation_suggestions=remediation,
                        verification_status=status,
                        processing_time=processing_time,
                        corrected_error_type=corrected_type if not is_correct else None,
                        corrected_severity=corrected_severity if not is_correct else None
                    )
                    
                except json.JSONDecodeError:
                    # JSON parsing failed, use raw response
                    pass
            
            # Fallback: couldn't parse JSON
            return Stage2Result(
                verified_errors=[],
                root_causes=[response[:500]],  # Use response as root cause
                analysis_details=[{'raw_response': response[:1000]}],
                remediation_suggestions=[response],
                verification_status='external_analyzed',
                processing_time=processing_time
            )
            
        except Exception as e:
            print(f"   ❌ External LLM error: {e}")
            processing_time = time.time() - start_time
            
            return Stage2Result(
                verified_errors=[],
                root_causes=[f"External LLM error: {str(e)}"],
                analysis_details=[],
                remediation_suggestions=["Unable to get remediation from external LLM"],
                verification_status='error',
                processing_time=processing_time
            )
    
    def _call_anthropic(self, prompt: str) -> str:
        
        try:
            import anthropic
            
            api_key = getattr(self, 'api_key', None) or os.getenv('ANTHROPIC_API_KEY')
            
            if not api_key:
                raise ValueError("Anthropic API Key is missing. Pass it to --api-key or set ANTHROPIC_API_KEY env var.")

            client = anthropic.Anthropic(api_key=api_key)
            
            response = client.messages.create(
                model="claude-3-haiku-20240307", 
                max_tokens=2500,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return response.content[0].text
            
        except Exception as e:
            raise Exception(f"Anthropic API error: {e}")
    
    def _call_gemini(self, prompt: str) -> str:
        """Call Google Gemini API"""
        try:
            import google.generativeai as genai
            
            api_key = os.getenv('GEMINI_API_KEY')
            genai.configure(api_key=api_key)
            
            model = genai.GenerativeModel('gemini-pro')
            response = model.generate_content(prompt)
            
            return response.text
            
        except Exception as e:
            raise Exception(f"Gemini API error: {e}")
    
    def _call_via_analyzer(self, log_content: str, stage1_result: Optional[Stage1Result]) -> str:
        """Fallback: Use existing LogAnalyzer"""
        try:
            critical_blocks = [{
                'start_line': 0,
                'end_line': len(log_content.split('\n')),
                'content': log_content[:15000]
            }]
            
            result = self.external_analyzer.analyze_logs(critical_blocks)
            return json.dumps(result)
            
        except Exception as e:
            raise Exception(f"Analyzer error: {e}")
    
    def _auto_save_to_rag(
        self,
        log_content: str,
        stage1_result: Optional[Stage1Result],
        stage2_result: Stage2Result
    ):
        """Automatically save new solution to RAG Knowledge Base"""
        try:
            # Determine error type (use corrected if available)
            error_type = stage2_result.corrected_error_type
            if not error_type and stage1_result:
                error_type = stage1_result.error_type
            if not error_type:
                error_type = 'unknown_error'
            
            # Format remediation steps for RAG
            remediation_steps = []
            for i, step in enumerate(stage2_result.remediation_suggestions, 1):
                if '\n      Command:' in step:
                    parts = step.split('\n      Command:')
                    remediation_steps.append({
                        'action': parts[0].strip(),
                        'command': parts[1].strip() if len(parts) > 1 else None
                    })
                else:
                    remediation_steps.append({
                        'action': step,
                        'command': None
                    })
            
            # Add to knowledge base
            self.solution_kb.add_from_analysis(
                error_type=error_type,
                log_content=log_content[:500],  # Sample of log
                root_causes=stage2_result.root_causes,
                remediation_steps=remediation_steps
            )
            
            print(f"   ✅ Solution saved to RAG Knowledge Base!")
            print(f"   📝 Error type: {error_type}")
            print(f"   📚 This solution will be used for similar errors in the future")
            
        except Exception as e:
            print(f"   ⚠️ Could not save to RAG: {e}")
    
    @torch.no_grad()
    def _run_stage1(self, log_content: str) -> Stage1Result:
        """Run Stage 1: Local LLM Analysis"""
        start_time = time.time()
        
        # Tokenize with line information
        encoded = self.tokenizer.encode_log_with_line_info(
            log_content,
            max_length=1024
        )
        
        # Convert to tensors
        input_ids = torch.tensor([encoded['input_ids']], device=self.device)
        attention_mask = torch.tensor([encoded['attention_mask']], device=self.device)
        
        # Get predictions
        predictions = self.local_model.predict(input_ids, attention_mask)
        
        # Extract error lines
        error_lines = []
        error_token_probs = predictions['error_token_probs'][0].cpu().numpy()
        
        for boundary in encoded['line_boundaries']:
            start = boundary['start_token']
            end = min(boundary['end_token'], len(error_token_probs))
            
            if start < end:
                line_prob = error_token_probs[start:end].max()
                
                if line_prob > 0.5:
                    error_lines.append({
                        'line_index': boundary['line_index'],
                        'error_probability': float(line_prob),
                        'content_preview': boundary['original_text'][:100]
                    })
        
        # Sort by probability
        error_lines.sort(key=lambda x: x['error_probability'], reverse=True)
        
        # Get error type with confidence
        error_type_probs = predictions['error_type_probs'][0].cpu().numpy()
        error_type_idx = error_type_probs.argmax()
        error_type = predictions['error_type'][0]
        error_type_confidence = float(error_type_probs[error_type_idx])
        
        # Get severity
        severity = predictions['severity'][0]
        
        # Overall confidence
        overall_confidence = float(predictions['confidence'][0].cpu())
        
        processing_time = time.time() - start_time
        
        return Stage1Result(
            error_lines=error_lines,
            error_type=error_type,
            error_type_confidence=error_type_confidence,
            severity=severity,
            overall_confidence=overall_confidence,
            processing_time=processing_time,
            raw_predictions={
                'error_type_probs': error_type_probs.tolist(),
                'severity_probs': predictions['severity_probs'][0].cpu().numpy().tolist()
            }
        )
    
    def _combine_results(
        self,
        stage1: Optional[Stage1Result],
        stage2: Optional[Stage2Result],
        total_time: float,
        mode: str
    ) -> TwoStageResult:
        """Combine results from both stages"""
        
        final_errors = []
        final_root_causes = []
        final_severity = 'unknown'
        confidence_score = 0.0
        
        # If we have Stage 2, prioritize its results
        if stage2 and stage2.verification_status != 'error':
            final_errors = stage2.verified_errors
            final_root_causes = stage2.root_causes
            
            # Use corrected values if available
            if stage2.corrected_severity:
                final_severity = stage2.corrected_severity
            elif stage1:
                final_severity = stage1.severity
            else:
                final_severity = 'error'
            
            if stage2.verification_status == 'confirmed' and stage1:
                # Boost confidence when verified
                confidence_score = min(stage1.overall_confidence * 1.2, 1.0)
            elif stage2.verification_status == 'rag_matched':
                # RAG match confidence
                confidence_score = 0.90
            elif stage1:
                confidence_score = stage1.overall_confidence * 0.8
            else:
                confidence_score = 0.85  # High confidence from external LLM alone
        
        # If only Stage 1
        elif stage1:
            final_errors = [
                {'lines': [e['line_index']], 'analysis': e['content_preview']}
                for e in stage1.error_lines
            ]
            final_root_causes = [f"{stage1.error_type} detected with {stage1.error_type_confidence:.2%} confidence"]
            final_severity = stage1.severity
            confidence_score = stage1.overall_confidence
        
        return TwoStageResult(
            stage1=stage1,
            stage2=stage2,
            final_errors=final_errors,
            final_root_causes=final_root_causes,
            final_severity=final_severity,
            confidence_score=confidence_score,
            total_processing_time=total_time,
            analysis_mode=mode
        )
    
    def analyze_file(
        self,
        log_path: str,
        mode: AnalysisStage = AnalysisStage.TWO_STAGE
    ) -> TwoStageResult:
        """Analyze a log file"""
        with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        return self.analyze(content, mode=mode, log_path=log_path)
    
    def generate_report(self, result: TwoStageResult) -> str:
        """Generate a human-readable report from analysis results"""
        report = []
        report.append("="*80)
        report.append("LOGSAGE TWO-STAGE ANALYSIS REPORT")
        report.append("="*80)
        report.append(f"Generated: {datetime.now().isoformat()}")
        report.append(f"Analysis Mode: {result.analysis_mode}")
        report.append(f"Total Processing Time: {result.total_processing_time:.2f}s")
        report.append("")
        
        # Summary
        report.append("SUMMARY")
        report.append("-"*40)
        report.append(f"Final Severity: {result.final_severity.upper()}")
        report.append(f"Confidence Score: {result.confidence_score:.2%}")
        report.append(f"Errors Found: {len(result.final_errors)}")
        report.append("")
        
        # Root Causes
        report.append("ROOT CAUSES")
        report.append("-"*40)
        if result.final_root_causes:
            for i, cause in enumerate(result.final_root_causes, 1):
                report.append(f"{i}. {cause}")
        else:
            report.append("No root causes identified")
        report.append("")
        
        # Stage 1 Details
        if result.stage1:
            report.append("STAGE 1: LOCAL LLM ANALYSIS")
            report.append("-"*40)
            report.append(f"Error Type: {result.stage1.error_type}")
            report.append(f"Confidence: {result.stage1.error_type_confidence:.2%}")
            report.append(f"Severity: {result.stage1.severity}")
            report.append(f"Processing Time: {result.stage1.processing_time:.2f}s")
            
            # Add error lines with line numbers
            if result.stage1.error_lines:
                report.append("")
                report.append(f"Error Lines Detected ({len(result.stage1.error_lines)} total):")
                for err in result.stage1.error_lines[:10]:  # Show top 10 in report
                    line_num = err['line_index'] + 1
                    prob = err['error_probability'] * 100
                    preview = err['content_preview'][:70]
                    if len(err['content_preview']) > 70:
                        preview += "..."
                    report.append(f"  Line {line_num:4d} ({prob:5.1f}%): {preview}")
            report.append("")
        
        # Stage 2 Details
        if result.stage2:
            if result.stage2.verification_status == 'rag_matched':
                report.append("STAGE 2: RAG KNOWLEDGE BASE MATCH")
            else:
                report.append("STAGE 2: EXTERNAL LLM VERIFICATION")
            report.append("-"*40)
            report.append(f"Verification Status: {result.stage2.verification_status}")
            report.append(f"Processing Time: {result.stage2.processing_time:.2f}s")
            
            # Show if error type was corrected
            if result.stage2.corrected_error_type:
                report.append(f"Corrected Error Type: {result.stage2.corrected_error_type}")
            
            if result.stage2.remediation_suggestions:
                report.append("")
                report.append("Remediation Steps:")
                for i, suggestion in enumerate(result.stage2.remediation_suggestions, 1):
                    # Handle multi-line suggestions (commands)
                    lines = suggestion.split('\n')
                    report.append(f"  {i}. {lines[0]}")
                    for line in lines[1:]:
                        report.append(f"     {line}")
            report.append("")
        
        report.append("="*80)
        
        return "\n".join(report)
    
    def save_to_rag(self) -> bool:
        """Save the last analysis result to RAG knowledge base"""
        if not self.solution_kb:
            print("❌ RAG Knowledge Base not available")
            return False
        
        if not hasattr(self, '_last_analysis_for_rag'):
            print("❌ No analysis to save. Run an analysis first.")
            return False
        
        data = self._last_analysis_for_rag
        
        try:
            self.solution_kb.add_from_analysis(
                error_type=data['error_type'],
                log_content=data['log_content'],
                root_causes=data['root_causes'],
                remediation_steps=data['remediation_steps']
            )
            print("✅ Solution saved to RAG Knowledge Base!")
            return True
        except Exception as e:
            print(f"❌ Error saving to RAG: {e}")
            return False
    
    def get_kb_stats(self) -> Dict:
        """Get knowledge base statistics"""
        if self.solution_kb:
            return self.solution_kb.get_stats()
        return {'error': 'Knowledge base not loaded'}


# Main entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="LogSage Two-Stage Analysis")
    parser.add_argument("log_file", help="Path to log file to analyze")
    parser.add_argument("--local-model", type=str, default="./models/local_llm/best_model.pt",
                       help="Path to local LLM checkpoint")
    parser.add_argument("--provider", type=str, default=None,
                       choices=["openai", "anthropic", "gemini"],
                       help="External LLM provider")
    parser.add_argument("--api-key", type=str, help="API key for external LLM")
    parser.add_argument("--mode", type=str, default="two_stage",
                       choices=["local_only", "external_only", "two_stage"],
                       help="Analysis mode")
    parser.add_argument("--threshold", type=float, default=0.7,
                       help="Confidence threshold for triggering Stage 2")
    parser.add_argument("--rag-threshold", type=float, default=0.5,
                       help="RAG confidence threshold (default: 0.5)")
    parser.add_argument("--always-verify", action="store_true",
                       help="Always run Stage 2 verification")
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = TwoStageAnalyzer(
        local_model_path=args.local_model,
        external_llm_provider=args.provider,
        external_api_key=args.api_key,
        confidence_threshold=args.threshold,
        always_verify=args.always_verify,
        rag_threshold=args.rag_threshold
    )
    
    # Run analysis
    mode = AnalysisStage(args.mode)
    result = analyzer.analyze_file(args.log_file, mode=mode)
    
    # Print report
    report = analyzer.generate_report(result)
    print("\n" + report)
    
    # Save report
    report_path = args.log_file.replace('.log', '_analysis_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\n📄 Report saved to: {report_path}")
