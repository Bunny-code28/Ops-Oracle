import json
from typing import Dict, List, Optional
from remediation_tools import RemediationTools

class SolutionGenerator:
    """Generate and execute remediation solutions based on root cause analysis"""
    
    def __init__(self, llm_analyzer=None):
        self.llm_analyzer = llm_analyzer
        self.tools = RemediationTools()
        self.knowledge_base = self._load_knowledge_base()
    
    def _load_knowledge_base(self) -> Dict:
        """Load remediation knowledge base"""
        return {
            "Unit test failure": {
                "solutions": ["retry_failed_tests", "jest_clear_cache", "pytest_clear_cache"],
                "priority": ["retry_failed_tests", "clear_cache"]
            },
            "Database connection failure": {
                "solutions": ["fix_database_connection", "restart_database", "run_migrations"],
                "priority": ["fix_database_connection"]
            },
            "Permission error": {
                "solutions": ["fix_permissions", "update_config"],
                "priority": ["fix_permissions"]
            },
            "Dependency error": {
                "solutions": ["reinstall_dependencies", "clear_cache", "update_config"],
                "priority": ["reinstall_dependencies"]
            },
            "Compilation error": {
                "solutions": ["clear_cache", "reinstall_dependencies", "fix_imports"],
                "priority": ["clear_cache"]
            },
            "Network error": {
                "solutions": ["retry_request", "update_config", "check_firewall"],
                "priority": ["retry_request"]
            },
            "Container error": {
                "solutions": ["docker_rebuild", "clear_cache", "restart_service"],
                "priority": ["docker_rebuild"]
            }
        }
    
    def generate_solution_plan(self, root_causes: List[str], error_details: List[Dict]) -> Dict:
        """Generate a remediation plan based on root causes"""
        
        recommended_tools = self._get_recommended_tools(root_causes, error_details)
        
        solution_plan = {
            "root_causes": root_causes,
            "recommended_actions": recommended_tools,
            "execution_order": self._determine_execution_order(recommended_tools),
            "confidence": self._calculate_confidence(root_causes, recommended_tools)
        }
        
        return solution_plan
    
    def execute_remediation(self, solution_plan: Dict, auto_execute: bool = False) -> Dict:
        """Execute the remediation plan"""
        
        results = {
            "plan": solution_plan,
            "executions": [],
            "success": False,
            "summary": ""
        }
        
        if not auto_execute:
            print("\n📋 PROPOSED REMEDIATION PLAN:")
            print("-" * 40)
            for i, action in enumerate(solution_plan["execution_order"], 1):
                print(f"{i}. {action['tool']}: {action['description']}")
            
            confirm = input("\nExecute this plan? (y/n): ").lower()
            if confirm != 'y':
                results["summary"] = "Remediation cancelled by user"
                return results
        
        # Execute tools
        for action in solution_plan["execution_order"]:
            tool_name = action["tool"]
            params = action.get("parameters", {})
            
            print(f"\n🔧 Executing: {tool_name}")
            
            if hasattr(self.tools, tool_name):
                result = getattr(self.tools, tool_name)(**params)
                results["executions"].append({
                    "tool": tool_name,
                    "result": result,
                    "success": result.get("success", False)
                })
                
                if result.get("success"):
                    print(f"   ✅ {result.get('message', 'Success')}")
                else:
                    print(f"   ❌ Failed: {result.get('error', 'Unknown error')}")
        
        # Determine overall success
        successful_tools = sum(1 for e in results["executions"] if e["success"])
        total_tools = len(results["executions"])
        
        results["success"] = successful_tools == total_tools
        results["summary"] = f"Executed {successful_tools}/{total_tools} remediation actions successfully"
        
        return results
    
    def _get_recommended_tools(self, root_causes: List[str], error_details: List[Dict]) -> List[Dict]:
        """Get recommended tools based on root causes"""
        
        recommendations = []
        processed_tools = set()
        
        for cause in root_causes:
            # Find matching knowledge base entry
            for kb_key, kb_value in self.knowledge_base.items():
                if kb_key.lower() in cause.lower():
                    for tool in kb_value["priority"]:
                        if tool not in processed_tools:
                            recommendations.append({
                                "tool": tool,
                                "description": f"Fix issue: {cause}",
                                "parameters": {},
                                "critical": True
                            })
                            processed_tools.add(tool)
                    break
        
        # Add general cleanup if needed
        if recommendations and "clear_cache" not in processed_tools:
            recommendations.insert(0, {
                "tool": "clear_cache",
                "description": "Clear all caches",
                "parameters": {"cache_type": "all"},
                "critical": False
            })
        
        return recommendations
    
    def _determine_execution_order(self, recommendations: List[Dict]) -> List[Dict]:
        """Determine optimal execution order"""
        
        # Sort: non-critical first, then critical
        non_critical = [r for r in recommendations if not r.get("critical", False)]
        critical = [r for r in recommendations if r.get("critical", False)]
        
        return non_critical + critical
    
    def _calculate_confidence(self, root_causes: List[str], recommendations: List[Dict]) -> float:
        """Calculate confidence score"""
        
        if not recommendations:
            return 0.0
        
        # Check how many root causes match our knowledge base
        matches = 0
        for cause in root_causes:
            for kb_key in self.knowledge_base.keys():
                if kb_key.lower() in cause.lower():
                    matches += 1
                    break
        
        confidence = (matches / len(root_causes)) * 100 if root_causes else 0
        return min(confidence, 100.0)