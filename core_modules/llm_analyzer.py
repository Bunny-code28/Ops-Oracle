import json
import openai
from typing import List, Dict, Optional
import anthropic
from datetime import datetime
import google.generativeai as genai  # <-- 1. IMPORT ADDED

class LogAnalyzer:
    def __init__(self, llm_provider='openai', api_key=None, model=None):
        self.llm_provider = llm_provider
        self.api_key = api_key
        
        if llm_provider == 'openai':
            openai.api_key = api_key
            self.model = model or 'gpt-3.5-turbo'
        elif llm_provider == 'anthropic':
            self.client = anthropic.Anthropic(api_key=api_key)
            self.model = model or 'claude-3-sonnet-20240229'
        
        # --- 2. GEMINI CLIENT BLOCK ADDED ---
        elif llm_provider == 'gemini':
            genai.configure(api_key=api_key)
            self.model = model or 'gemini-1.5-flash' 
            self.client = genai.GenerativeModel(
                self.model,
                # This is critical: It forces Gemini to output only JSON,
                # which makes parsing much more reliable.
                generation_config=genai.types.GenerationConfig(
                    response_mime_type="application/json"
                )
            )
        # --- END OF BLOCK ---
        
        else:
            # Updated error to show all supported providers
            raise ValueError(f"Unsupported LLM provider: {llm_provider}. Supported: openai, anthropic, gemini")
    
    def create_analysis_prompt(self, critical_log_blocks: List[Dict]) -> str:
        """Create structured prompt for root cause analysis."""
        
        # Format log blocks
        formatted_blocks = []
        for block in critical_log_blocks:
            formatted_blocks.append(
                f"[Lines {block['start_line']}-{block['end_line']}]:\n{block['content']}"
            )
        
        # --- IMPORTANT ---
        # This prompt is excellent and will work perfectly with Gemini.
        # The key is that it asks for a JSON object.
        prompt = f"""You are an expert CI/CD pipeline debugger. Analyze the following failed CI/CD pipeline logs and identify the root cause of failure.

## Task Instructions:
1. Identify the specific error lines that caused the pipeline failure
2. Provide a clear analysis of what went wrong
3. Determine the root cause(s) of the failure
4. Focus on actual errors, not warnings or informational messages

## Critical Log Sections:
{chr(10).join(formatted_blocks)}

## Required Output Format:
Return a JSON object with the following structure:
{{
    "log_analysis": [
        {{
            "error_logs": [[start_line, end_line], ...],
            "analysis": "Clear description of what failed"
        }}
    ],
    "root_cause": ["Primary root cause", "Secondary root cause if applicable"]
}}

## Example Output:
{{
    "log_analysis": [
        {{
            "error_logs": [[434, 437], [678], [789, 795]],
            "analysis": "Unit test TestNsqProducerSend failed with assertion error"
        }}
    ],
    "root_cause": ["Unit test execution failure", "Missing dependency in test environment"]
}}

Analyze the logs and provide your response in the exact JSON format specified above:"""
        
        return prompt
    
    def analyze_logs(self, critical_log_blocks: List[Dict]) -> Dict:
        """Send prompt to LLM and parse response."""
        prompt = self.create_analysis_prompt(critical_log_blocks)
        
        try:
            if self.llm_provider == 'openai':
                response = self._call_openai(prompt)
            elif self.llm_provider == 'anthropic':
                response = self._call_anthropic(prompt)
            
            # --- 3. HOOK FOR GEMINI ADDED ---
            elif self.llm_provider == 'gemini':
                response = self._call_gemini(prompt)
            # --- END OF BLOCK ---
            
            else:
                raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
            
            # Parse JSON response
            result = self._parse_llm_response(response)
            return result
            
        except Exception as e:
            print(f"❌ Error calling LLM API: {str(e)}")
            # Return a proper failure status that the rest of the app will understand
            return {
                "status": "error",
                "message": str(e),
                "error": str(e),
                "log_analysis": [],
                "root_cause": [] # <-- Must be empty to prevent false positives
            }
    
    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API."""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a CI/CD pipeline debugging expert."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=2000
            )
            return response.choices[0].message.content
        except ImportError:
            # Fallback to older OpenAI API
            import openai
            openai.api_key = self.api_key
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a CI/CD pipeline debugging expert."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=2000
            )
            return response.choices[0].message.content
    
    def _call_anthropic(self, prompt: str) -> str:
        """Call Anthropic API."""
        response = self.client.messages.create(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=2000,
            temperature=0.1
        )
        return response.content[0].text

    # --- 4. NEW METHOD FOR GEMINI ADDED ---
    def _call_gemini(self, prompt: str) -> str:
        """Call Google Gemini API."""
        response = self.client.generate_content(prompt)
        # Thanks to the generation_config in __init__,
        # response.text will be a clean JSON string.
        return response.text
    # --- END OF BLOCK ---

    def _parse_llm_response(self, response: str) -> Dict:
        """Parse LLM response to extract JSON."""
        # This parsing logic is robust and will work for Gemini's
        # JSON output perfectly. No changes needed here.
        try:
            # Try to extract JSON from response
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
            else:
                raise ValueError("No JSON found in response")
                
        except json.JSONDecodeError as e:
            # Fallback: try to extract information manually
            return {
                "log_analysis": [{
                    "error_logs": [],
                    "analysis": "Failed to parse LLM response"
                }],
                "root_cause": ["Unable to determine root cause"],
                "raw_response": response
            }