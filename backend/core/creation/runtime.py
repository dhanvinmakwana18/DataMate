from core.creation.spec import GeneratedAISystemSpec, NodeSpecification
from core.graph.executor import ExecutionGraph
from core.graph.contracts import GraphNode
from typing import Dict, Any, Callable
import structlog

log = structlog.get_logger()

class GeneratedAISystem:
    """RUNTIME instance of AI system.
    
    Built FROM spec, never stored.
    Contains closures, thread pools, callbacks, etc.
    Cannot be serialized.
    """
    
    def __init__(
        self,
        spec,
        container,
        execution_graph=None,
        resolved_capabilities=None,
        config=None,
        metadata=None,
        evaluation_plan=None,
):
        """Initialize a GeneratedAISystem runtime instance.

        Parameters:
            spec: AISystemSpecification - the original user specification
            container: Any - dependency injection container
            execution_graph: ExecutionGraph - pre-built graph (optional, auto-built if omitted)
            resolved_capabilities: list[str] - capability names actually used
            config: dict - system configuration
            metadata: dict - status metadata (e.g. {"status": "GENERATED"})
            evaluation_plan: EvaluationPlan or None - evaluation configuration
        """
        self.spec = spec
        self.specification = spec
        self.container = container
        if execution_graph is not None:
            self.execution_graph = execution_graph
        else:
            self.execution_graph = self._build_graph(spec, container)
        self.resolved_capabilities = (
            resolved_capabilities if resolved_capabilities is not None else []
        )
        self.config = config if config is not None else {}
        self.metadata = metadata if metadata is not None else {}
        self.evaluation_plan = evaluation_plan
    
    def _build_graph(self, spec: GeneratedAISystemSpec, container) -> ExecutionGraph:
        """Build runtime ExecutionGraph from serializable spec.
        
        This is where runtime objects are created.
        Closures, callbacks, thread pools all instantiated here.
        """
        
        log.info("building_execution_graph", system_id=spec.id)
        
        # Create nodes from topology
        nodes_dict: Dict[str, GraphNode] = {}
        
        for node_spec in spec.graph_topology.nodes:
            node = self._create_node_from_spec(node_spec, container)
            nodes_dict[node_spec.name] = node
        
        # Create ExecutionGraph
        execution_graph = ExecutionGraph()
        
        for name, node in nodes_dict.items():
            execution_graph.add_node(node)
            
        execution_graph.set_entry_point(spec.graph_topology.entry_point)
        
        # Wire up dependencies
        for edge in spec.graph_topology.edges:
            source_node = nodes_dict[edge.source]
            target_node = nodes_dict[edge.target]
            
            # Note: in Syntera's current executor, edges denote dataflow/sequence. 
            # Dependencies block nodes until complete.
            execution_graph.add_edge(edge.source, edge.target)
            
            # Runtime dependency: target node depends on source node output
            # We assume current graph logic supports add_dependency(node_name, list_of_dependencies)
            # which might need resolving based on current executor API
            execution_graph.add_dependency(edge.target, [edge.source])
        
        log.info("execution_graph_built", node_count=len(nodes_dict), edge_count=len(spec.graph_topology.edges))
        
        return execution_graph
    
    def _create_node_from_spec(self, node_spec: NodeSpecification, container) -> GraphNode:
        """Create runtime Node from NodeSpecification.
        
        This is where:
        - Callbacks get created
        - Tools get instantiated
        - Closures get defined
        - All non-serializable objects come into existence
        """
        
        log.info("creating_node", name=node_spec.name, type=node_spec.node_type)
        
        # Get the capability implementation
        capability = container.get_capability(node_spec.capability)
        
        # Let capability build the node
        node = capability.build_node(
            name=node_spec.name,
            config=node_spec.config,
            inputs=node_spec.inputs,
            outputs=node_spec.outputs
        )
        
        return node
    
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the system"""
        from core.graph.contracts import GraphState
        class SpecState(GraphState):
            pass
            
        state = SpecState.model_validate(input_data)
        result = self.execution_graph.run(state)
        return result.final_state.model_dump()
    
    def get_spec(self) -> GeneratedAISystemSpec:
        """Get serializable spec (for storage)"""
        return self.spec
