"""
GIS Agent Implementation - with CRS-aware web map handling
"""

import os
import asyncio
import time
import json
import re
from collections import deque
from pydantic import SecretStr
from typing import Optional, List, Any, Dict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_community.cache import InMemoryCache
from langchain_core.globals import set_llm_cache

load_dotenv()

# Configuration
AZURE_OPENAI_API_KEY: Optional[str] = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT: Optional[str] = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION: Optional[str] = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_OPENAI_DEPLOYMENT_NAME: Optional[str] = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

MCP_SERVER_URL: str = "http://localhost:9010/mcp"
DEFAULT_TEMPERATURE: float = 0.1
MAX_REQUESTS_PER_MINUTE: int = 5
RATE_LIMIT_WINDOW: int = 60
MAX_RETRIES: int = 3

CRS_MAPPING: Dict[str, str] = {
    "eu89 utm-sone 32": "EPSG:25832",
    "eu89 utm sone 32": "EPSG:25832",
    "euref89 utm sone 32": "EPSG:25832",
    "etrs89 utm32": "EPSG:25832",
    "utm32n": "EPSG:25832",
    "utm32": "EPSG:25832",
    "eu89 utm-sone 33": "EPSG:25833",
    "eu89 utm sone 33": "EPSG:25833",
    "euref89 utm sone 33": "EPSG:25833",
    "etrs89 utm33": "EPSG:25833",
    "utm33n": "EPSG:25833",
    "utm33": "EPSG:25833",
    "eu89 utm-sone 35": "EPSG:25835",
    "etrs89 utm35": "EPSG:25835",
    "wgs84": "EPSG:4326",
    "wgs 84": "EPSG:4326",
}


# Tool schema definitions for validation
TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "save_results": {
        "required": ["data"],
        "types": {
            "data": dict,
            "filename": str,
            "formats": list,
            "folder": str,
        },
        "validators": {
            "data": lambda d: isinstance(d, dict) and len(d) > 0,
        },
        "hints": {
            "data": "Must be a dict with 'geometry' key containing WKT string. Example: {'geometry': 'POINT(8 58)', 'status': 'success'}",
        }
    },
    "create_web_map": {
        "required": ["layers"],
        "types": {
            "layers": list,
            "filename": str,
            "title": str,
            "output_dir": str,
            "basemap": str,
        },
        "validators": {
            "layers": lambda l: isinstance(l, list) and len(l) > 0 and all(
                isinstance(layer, dict) and "data" in layer for layer in l
            ),
        },
        "layer_data_validator": lambda data: (
            isinstance(data, str) or  # File path or WKT
            (isinstance(data, dict) and data.get("type") in ["Point", "Polygon", "LineString", "MultiPoint", "MultiPolygon", "MultiLineString", "Feature", "FeatureCollection"])
        ),
        "hints": {
            "layers": "Each layer must have 'data' (file path or WKT string) and optional 'style'. GeoJSON dicts are NOT supported directly.",
        }
    },
    "buffer": {
        "required": ["geometry", "distance"],
        "types": {
            "geometry": str,
            "distance": (int, float),
            "resolution": int,
        },
        "validators": {
            "geometry": lambda g: isinstance(g, str) and any(
                g.strip().upper().startswith(t) for t in ["POINT", "POLYGON", "LINESTRING", "MULTI"]
            ),
        },
        "hints": {
            "geometry": "Must be a WKT string like 'POINT(8 58)' or 'POLYGON((...))'. NOT GeoJSON.",
            "distance": "Distance in units of input CRS. For EPSG:4326, use meters by projecting first.",
        }
    },
    "project_geometry": {
        "required": ["geometry", "source_crs", "target_crs"],
        "types": {
            "geometry": str,
            "source_crs": str,
            "target_crs": str,
        },
        "validators": {
            "geometry": lambda g: isinstance(g, str) and len(g) > 5,
            "source_crs": lambda c: isinstance(c, str) and ("EPSG:" in c.upper() or c.upper().startswith("+")),
            "target_crs": lambda c: isinstance(c, str) and ("EPSG:" in c.upper() or c.upper().startswith("+")),
        },
        "hints": {
            "source_crs": "Use format 'EPSG:XXXX' like 'EPSG:4326' or 'EPSG:25832'",
            "target_crs": "Use format 'EPSG:XXXX' like 'EPSG:4326' or 'EPSG:25832'",
        }
    },
    "geometry_to_geojson": {
        "required": ["geometry"],
        "types": {
            "geometry": str,
        },
        "validators": {
            "geometry": lambda g: isinstance(g, str) and any(
                g.strip().upper().startswith(t) for t in ["POINT", "POLYGON", "LINESTRING", "MULTI"]
            ),
        },
        "hints": {
            "geometry": "Must be a WKT string",
        }
    },
}


class ToolSchemaValidator:
    """Validates tool arguments against known schemas before execution."""
    
    def __init__(self, schemas: Optional[Dict[str, Dict[str, Any]]] = None):
        self.schemas = schemas or TOOL_SCHEMAS
    
    def validate(self, tool_name: str, args: Dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        Validate tool arguments against schema.
        Returns (is_valid, error_message).
        """
        if tool_name not in self.schemas:
            return True, None  # No schema defined, allow
        
        schema = self.schemas[tool_name]
        errors = []
        
        # Check required parameters
        for required in schema.get("required", []):
            if required not in args or args[required] is None:
                hint = schema.get("hints", {}).get(required, "")
                errors.append(f"Missing required parameter '{required}'. {hint}")
        
        # Check types
        for param, expected_type in schema.get("types", {}).items():
            if param in args and args[param] is not None:
                if isinstance(expected_type, tuple):
                    if not isinstance(args[param], expected_type):
                        errors.append(f"Parameter '{param}' must be one of types {expected_type}, got {type(args[param]).__name__}")
                elif not isinstance(args[param], expected_type):
                    hint = schema.get("hints", {}).get(param, "")
                    errors.append(f"Parameter '{param}' must be {expected_type.__name__}, got {type(args[param]).__name__}. {hint}")
        
        # Run custom validators
        for param, validator in schema.get("validators", {}).items():
            if param in args and args[param] is not None:
                try:
                    if not validator(args[param]):
                        hint = schema.get("hints", {}).get(param, "Invalid value")
                        errors.append(f"Parameter '{param}' validation failed. {hint}")
                except Exception as e:
                    errors.append(f"Parameter '{param}' validation error: {str(e)}")
        
        # Special validation for create_web_map layers
        if tool_name == "create_web_map" and "layers" in args:
            layer_validator = schema.get("layer_data_validator")
            if layer_validator:
                for i, layer in enumerate(args.get("layers", [])):
                    if isinstance(layer, dict) and "data" in layer:
                        data = layer["data"]
                        # Check if data is a GeoJSON dict
                        if isinstance(data, dict):
                            if data.get("type") in ["Point", "Polygon", "LineString", "MultiPoint", 
                                                     "MultiPolygon", "MultiLineString", "Feature", 
                                                     "FeatureCollection", "GeometryCollection"]:
                                errors.append(
                                    f"Layer {i}: 'data' is a GeoJSON dict, but create_web_map only accepts "
                                    f"file paths (.shp, .geojson) or WKT strings. Save the GeoJSON to a file first."
                                )
                        elif isinstance(data, str):
                            # Check if it looks like a valid path or WKT
                            is_file_path = data.endswith(('.shp', '.geojson', '.gpkg', '.json'))
                            is_wkt = any(data.strip().upper().startswith(t) for t in 
                                        ["POINT", "POLYGON", "LINESTRING", "MULTI", "GEOMETRY"])
                            is_absolute_path = data.startswith('/') or (len(data) > 2 and data[1] == ':')
                            
                            if not (is_file_path or is_wkt or is_absolute_path):
                                errors.append(
                                    f"Layer {i}: 'data' value '{data[:50]}...' doesn't look like a valid "
                                    f"file path or WKT geometry."
                                )
        
        if errors:
            return False, "\n".join(errors)
        return True, None
    
    def fix_common_issues(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Attempt to fix common issues with tool arguments."""
        fixed_args = args.copy()
        
        if tool_name == "save_results":
            # If data is a string (geometry WKT), wrap it in a dict
            if isinstance(fixed_args.get("data"), str):
                geometry_str = fixed_args["data"]
                if any(geometry_str.strip().upper().startswith(t) for t in ["POINT", "POLYGON", "LINESTRING", "MULTI"]):
                    fixed_args["data"] = {"geometry": geometry_str, "status": "success"}
                    print(f"🔧 Auto-fixed: Wrapped geometry string in dict for save_results")
            
            # Ensure formats is a list
            if isinstance(fixed_args.get("formats"), str):
                fixed_args["formats"] = [fixed_args["formats"]]
                print(f"🔧 Auto-fixed: Converted formats string to list")
        
        if tool_name == "buffer":
            # Ensure distance is numeric
            if isinstance(fixed_args.get("distance"), str):
                try:
                    fixed_args["distance"] = float(fixed_args["distance"])
                    print(f"🔧 Auto-fixed: Converted distance to float")
                except ValueError:
                    pass
        
        return fixed_args


class InputPreprocessor:
    @staticmethod
    def extract_crs(text: str) -> Optional[str]:
        text_lower = text.lower()
        epsg_match = re.search(r'epsg[:\s]*(\d+)', text_lower)
        if epsg_match:
            return f"EPSG:{epsg_match.group(1)}"
        for pattern, epsg in CRS_MAPPING.items():
            if pattern in text_lower:
                return epsg
        return None
    
    @staticmethod
    def extract_utm_coordinates(text: str) -> Optional[Dict[str, float]]:
        patterns = [
            r'nord\s*[:\s]?\s*([\d.,]+).*?(?:øst|ost|east)\s*[:\s]?\s*([\d.,]+)',
            r'(?:øst|ost|east)\s*[:\s]?\s*([\d.,]+).*?nord\s*[:\s]?\s*([\d.,]+)',
        ]
        text_lower = text.lower()
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                groups = match.groups()
                try:
                    if pattern.startswith('(?:øst'):
                        east = float(groups[0].replace(',', '.'))
                        north = float(groups[1].replace(',', '.'))
                    else:
                        north = float(groups[0].replace(',', '.'))
                        east = float(groups[1].replace(',', '.'))
                    return {"north": north, "east": east, "x": east, "y": north}
                except ValueError:
                    continue
        return None
    
    @staticmethod
    def enrich_user_message(original_message: str, context: Dict[str, Any]) -> str:
        enrichments = []
        crs = InputPreprocessor.extract_crs(original_message)
        if crs:
            enrichments.append(f"[Detected CRS: {crs}]")
        coords = InputPreprocessor.extract_utm_coordinates(original_message)
        if coords:
            enrichments.append(f"[Detected UTM coordinates: x={coords['x']}, y={coords['y']}]")
        if context.get('saved_files'):
            files_info = "\n".join([f"  - {name}: {path}" for name, path in context['saved_files'].items()])
            enrichments.append(f"[Previously saved files:\n{files_info}]")
        if enrichments:
            return f"{original_message}\n\n" + "\n".join(enrichments)
        return original_message


class ResourceTracker:
    def __init__(self):
        self.saved_files: Dict[str, str] = {}
        self.file_crs: Dict[str, str] = {}  # Track CRS per file
        self.geometries: Dict[str, Any] = {}
        self.last_result: Optional[Any] = None
        self.reprojected_files: set = set()  # Track which files have been reprojected
    
    def extract_from_tool_result(self, tool_name: str, result: Any, context: Dict[str, Any]) -> None:
        if result is None:
            return
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except (json.JSONDecodeError, TypeError):
                pass
        if isinstance(result, dict):
            self._extract_from_dict(tool_name, result, context)
        elif isinstance(result, list):
            for item in result:
                if isinstance(item, dict):
                    self._extract_from_dict(tool_name, item, context)
    
    def _extract_from_dict(self, tool_name: str, data: dict, context: Dict[str, Any]) -> None:
        for key in ['path', 'file_path', 'filepath', 'output_path', 'saved_to']:
            if key in data and isinstance(data[key], str):
                path = data[key]
                filename = os.path.basename(path)
                name = os.path.splitext(filename)[0]
                self.saved_files[name] = path
                self.saved_files[filename] = path
                # Track CRS for this file
                if context.get('detected_crs'):
                    self.file_crs[path] = context['detected_crs']
                    self.file_crs[name] = context['detected_crs']
                print(f"📁 Tracked file: {name} -> {path}")
        
        if 'status' in data and data.get('status') == 'success':
            message = data.get('message', '')
            path_match = re.search(r'saved to[:\s]+([^\s,]+)', message, re.IGNORECASE)
            if path_match:
                path = path_match.group(1)
                filename = os.path.basename(path)
                name = os.path.splitext(filename)[0]
                self.saved_files[name] = path
                self.saved_files[filename] = path
                if context.get('detected_crs'):
                    self.file_crs[path] = context['detected_crs']
                print(f"📁 Tracked file: {name} -> {path}")
        
        if 'saved_files' in data and isinstance(data['saved_files'], list):
            for file_path in data['saved_files']:
                if isinstance(file_path, str):
                    filename = os.path.basename(file_path)
                    name = os.path.splitext(filename)[0]
                    self.saved_files[name] = file_path
                    self.saved_files[filename] = file_path
                    if context.get('detected_crs'):
                        self.file_crs[file_path] = context['detected_crs']
                    print(f"📁 Tracked file: {name} -> {file_path}")
        
        # Track reprojection
        if tool_name in ['project_geometry', 'reproject'] and 'target_crs' in str(data):
            if 'EPSG:4326' in str(data) or '4326' in str(data):
                for path in self.saved_files.values():
                    if 'wgs84' in path.lower() or '4326' in path:
                        self.reprojected_files.add(path)
        
        if 'geometry' in data:
            self.geometries[tool_name] = data['geometry']
            self.last_result = data
    
    def get_file_crs(self, file_ref: str) -> Optional[str]:
        """Get known CRS for a file."""
        if file_ref in self.file_crs:
            return self.file_crs[file_ref]
        for key, crs in self.file_crs.items():
            if file_ref in key or key in file_ref:
                return crs
        return None
    
    def is_reprojected_to_wgs84(self, file_ref: str) -> bool:
        """Check if file has been reprojected to WGS84."""
        return file_ref in self.reprojected_files or any(
            file_ref in f or f in file_ref for f in self.reprojected_files
        )
    
    def clear(self) -> None:
        self.saved_files.clear()
        self.file_crs.clear()
        self.geometries.clear()
        self.reprojected_files.clear()
        self.last_result = None


# CRITICAL: System prompt with VERY explicit reprojection requirement for prototype
SYSTEM_PROMPT: str = """You are a GIS assistant with access to geospatial tools.

CRITICAL RULES:

1. CRS USAGE:
   - EU89 UTM-sone 32 = EPSG:25832
   - EU89 UTM-sone 33 = EPSG:25833
   - WGS84 = EPSG:4326
   - If user specifies CRS, use it directly. Do NOT call get_utm_crs.

2. COORDINATES:
   - "Nord" = Y (northing), "Øst" = X (easting)

3. ⚠️ WEB MAPS - MANDATORY REPROJECTION ⚠️:
   Web maps (create_web_map) ONLY work with EPSG:4326 (WGS84) coordinates!
   
   If your data is in UTM (EPSG:25832, 25833, etc.), you MUST:
   
   Step 1: Read the UTM file with read_file_gpd
   Step 2: Call project_geometry to convert to EPSG:4326:
           project_geometry(geometry=<the_geometry>, source_crs='EPSG:25832', target_crs='EPSG:4326')
   Step 3: Save the reprojected result with save_results (use filename like 'buffer_wgs84')
   Step 4: Use the NEW WGS84 file for create_web_map
   
   NEVER skip Step 2! If you do, the map will show nothing because UTM coordinates 
   like (439311, 6456800) are interpreted as degrees, placing the data in the wrong location.

4. FILE PATHS:
   - ALWAYS use exact paths from [Previously saved files:] list shown in context
   - Paths on MCP server are like: /root/.gis_mcp/data/outputs/filename.geojson
   - NEVER guess or construct file paths yourself

5. ⚠️ SAVING DATA with save_results ⚠️:
   - The 'data' parameter is REQUIRED and MUST be a dictionary
   - For geometry data, use: {"geometry": "POINT(...)" or "POLYGON(...)", "status": "success"}
   - The 'geometry' value MUST be a WKT string, NOT a GeoJSON object
   - Example: save_results(data={"geometry": "POINT(8.0 58.1)", "status": "success"}, filename="mypoint", formats=["geojson"])
   - NEVER pass a string or list directly as 'data' - always wrap in a dict with 'geometry' key

6. ⚠️ create_web_map LAYER DATA ⚠️:
   - ONLY accepts: 1) File paths (.shp, .geojson), 2) WKT strings, 3) GeoDataFrames
   - Use file paths: {"data": "/path/to/file.geojson", "style": {"color": "red", "label": "My Layer"}}
   - Or WKT: {"data": "POINT(8.0 58.1)", "style": {"color": "blue"}}
   - NEVER pass GeoJSON dict objects directly to create_web_map - save to file first!

7. ⚠️ BUFFERS (DISTANCE UNITS) ⚠️:
   - The buffer() tool distance is in the UNITS OF THE INPUT CRS.
   - If input CRS is EPSG:4326 (degrees), DO NOT buffer using degree approximations (e.g. 0.01).
     This produces ellipses and wrong distances.
   - For any buffer request in meters/kilometers:
       Step A: project_geometry from EPSG:4326 to a metric CRS (e.g., EPSG:25832 in Norway south)
       Step B: buffer with distance in meters (e.g., 1000)
       Step C: project_geometry back to EPSG:4326
       Step D: save_results and use the EPSG:4326 output in create_web_map

8. ⚠️ TASK COMPLETION - CRITICAL ⚠️:
   - ALWAYS complete ALL steps of a task before responding to the user
   - NEVER say "I will do this next" or "wait a moment" - just DO IT immediately
   - If a task requires multiple tool calls, make them ALL before sending any response
   - Only respond to the user when the task is FULLY complete with a working result
   - If you encounter an error, fix it immediately and continue - don't ask the user
"""


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: deque = deque()
    
    async def wait_if_needed(self) -> None:
        now = time.time()
        while self.requests and self.requests[0] < now - self.window_seconds:
            self.requests.popleft()
        if len(self.requests) >= self.max_requests:
            sleep_time = self.requests[0] + self.window_seconds - now
            if sleep_time > 0:
                print(f"Rate limit reached. Waiting {sleep_time:.1f} seconds...")
                await asyncio.sleep(sleep_time)
                await self.wait_if_needed()
                return
        self.requests.append(now)


class ConversationHistory:
    def __init__(self):
        self.messages: List[Any] = []
    
    def add_user_message(self, content: str) -> None:
        self.messages.append(HumanMessage(content=content))
    
    def add_ai_message(self, content: str | list) -> None:
        self.messages.append(AIMessage(content=content))
    
    def get_messages(self) -> List[Any]:
        return self.messages.copy()
    
    def clear(self) -> None:
        self.messages.clear()


class SmartAgent:
    def __init__(self, agent: Any, max_retries: int = MAX_RETRIES):
        self.agent = agent
        self.max_retries = max_retries
        self.preprocessor = InputPreprocessor()
        self.resource_tracker = ResourceTracker()
        self.current_context: Dict[str, Any] = {}
        self.schema_validator = ToolSchemaValidator()
    
    def update_context_from_message(self, message: str) -> None:
        crs = self.preprocessor.extract_crs(message)
        if crs:
            self.current_context['detected_crs'] = crs
        coords = self.preprocessor.extract_utm_coordinates(message)
        if coords:
            self.current_context['detected_coords'] = coords
        if self.resource_tracker.saved_files:
            self.current_context['saved_files'] = self.resource_tracker.saved_files.copy()
    
    def _extract_tool_results(self, result: dict) -> None:
        for msg in result.get("messages", []):
            if isinstance(msg, ToolMessage):
                content = msg.content
                if isinstance(content, str):
                    try:
                        content = json.loads(content)
                    except (json.JSONDecodeError, TypeError):
                        pass
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and 'text' in item:
                            try:
                                text_content = json.loads(item['text'])
                                self.resource_tracker.extract_from_tool_result(
                                    getattr(msg, 'name', 'unknown'), 
                                    text_content,
                                    self.current_context
                                )
                            except (json.JSONDecodeError, TypeError):
                                pass
                elif isinstance(content, dict):
                    self.resource_tracker.extract_from_tool_result(
                        getattr(msg, 'name', 'unknown'),
                        content,
                        self.current_context
                    )
    
    def _check_web_map_without_reprojection(self, result: dict) -> Optional[str]:
        """Detect if create_web_map was called without reprojecting from UTM to WGS84."""
        tool_calls_made = []
        
        for msg in result.get("messages", []):
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls_made.append(tc.get('name', ''))
        
        # Check if create_web_map was called
        if 'create_web_map' not in tool_calls_made:
            return None
        
        # Check if any reprojection was done
        reproject_tools = {'project_geometry', 'reproject_raster', 'transform_coordinates', 'reproject'}
        did_reproject = any(t in reproject_tools for t in tool_calls_made)
        
        # Get the current CRS
        detected_crs = self.current_context.get('detected_crs', '')
        
        if detected_crs and detected_crs != 'EPSG:4326' and not did_reproject:
            return (
                f"⛔ CRITICAL ERROR: You called create_web_map with data in {detected_crs}, "
                f"but web maps require EPSG:4326 (WGS84)!\n\n"
                f"The map will NOT display correctly. You MUST:\n"
                f"1. Use project_geometry to convert from {detected_crs} to EPSG:4326\n"
                f"2. Save the reprojected data\n"
                f"3. Use the reprojected file for create_web_map\n\n"
                f"Please do this now."
            )
        
        return None
    
    def _validate_pending_tool_calls(self, result: dict) -> Optional[str]:
        """
        Validate tool calls in the result before they are executed.
        Returns error message if validation fails, None if all valid.
        """
        validation_errors = []
        
        for msg in result.get("messages", []):
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_name = tc.get('name', '')
                    args = tc.get('args', {})
                    
                    # Try to auto-fix common issues first
                    fixed_args = self.schema_validator.fix_common_issues(tool_name, args)
                    if fixed_args != args:
                        tc['args'] = fixed_args
                        args = fixed_args
                    
                    # Validate against schema
                    is_valid, error = self.schema_validator.validate(tool_name, args)
                    if not is_valid:
                        validation_errors.append(f"Tool '{tool_name}': {error}")
        
        if validation_errors:
            return "⛔ SCHEMA VALIDATION ERRORS:\n" + "\n".join(validation_errors)
        return None
    
    def _pre_validate_tool_calls(self, messages: List[Any]) -> Optional[str]:
        """
        Pre-validate tool calls from AI messages before execution.
        This catches errors before they reach the MCP server.
        """
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls:
                errors = []
                for tc in msg.tool_calls:
                    tool_name = tc.get('name', '')
                    args = tc.get('args', {})
                    
                    is_valid, error = self.schema_validator.validate(tool_name, args)
                    if not is_valid:
                        errors.append(f"Tool '{tool_name}':\n{error}")
                
                if errors:
                    return "\n\n".join(errors)
        return None
    
    async def ainvoke(self, inputs: dict) -> dict:
        messages = inputs.get("messages", []).copy()
        
        for attempt in range(self.max_retries + 1):
            try:
                result = await self.agent.ainvoke({"messages": messages})
                
                # Validate tool calls BEFORE checking results
                validation_error = self._validate_pending_tool_calls(result)
                if validation_error and attempt < self.max_retries:
                    print(f"⚠️  Schema validation failed (attempt {attempt + 1}):")
                    print(f"   {validation_error[:200]}...")
                    context_info = self._build_context_info()
                    messages.append(SystemMessage(
                        content=f"[SCHEMA VALIDATION ERROR] Your tool call has invalid parameters:\n\n{validation_error}\n\n{context_info}\n\nPlease fix the parameters and try again."
                    ))
                    continue
                
                self._extract_tool_results(result)
                
                # Check for web map without reprojection
                crs_error = self._check_web_map_without_reprojection(result)
                if crs_error and attempt < self.max_retries:
                    print(f"⚠️  CRS Error detected!")
                    print(crs_error)
                    
                    messages.append(SystemMessage(content=crs_error))
                    continue
                
                # Check for other tool errors
                error = self._extract_error(result)
                if error and attempt < self.max_retries:
                    hint = self._generate_hint(error)
                    print(f"⚠️  Tool error (attempt {attempt + 1}): {error[:100]}...")
                    print(f"   Retrying with hint: {hint}")
                    context_info = self._build_context_info()
                    messages.append(SystemMessage(
                        content=f"[CORRECTION NEEDED] The tool call failed: {error}\n\n{hint}{context_info}\n\nPlease fix and try again."
                    ))
                    continue
                
                return result
                
            except Exception as e:
                error_str = str(e)
                if attempt < self.max_retries:
                    hint = self._generate_hint(error_str)
                    context_info = self._build_context_info()
                    print(f"⚠️  Error (attempt {attempt + 1}): {error_str[:100]}...")
                    messages.append(SystemMessage(
                        content=f"[ERROR] The previous tool call failed: {error_str}\n\n{hint}{context_info}\n\nPlease use a different approach."
                    ))
                    continue
                else:
                    raise
        
        return result
    
    def _build_context_info(self) -> str:
        context_info = ""
        if self.current_context.get('detected_crs'):
            crs = self.current_context['detected_crs']
            context_info += f"\nKnown CRS: {crs}"
            if crs != 'EPSG:4326':
                context_info += " ⚠️ Remember: Web maps need EPSG:4326!"
        if self.current_context.get('detected_coords'):
            coords = self.current_context['detected_coords']
            context_info += f"\nKnown coordinates: x={coords['x']}, y={coords['y']}"
        if self.resource_tracker.saved_files:
            context_info += "\n\nSaved files:"
            for name, path in self.resource_tracker.saved_files.items():
                crs = self.resource_tracker.get_file_crs(name)
                crs_info = f" (CRS: {crs})" if crs else ""
                context_info += f"\n  - {name}: {path}{crs_info}"
        return context_info
    
    def _extract_error(self, result: dict) -> Optional[str]:
        for msg in result.get("messages", []):
            if isinstance(msg, ToolMessage):
                content = str(msg.content)
                if "error" in content.lower() or "failed" in content.lower():
                    return content
        return None
    
    def _generate_hint(self, error: str) -> str:
        error_lower = error.lower()
        
        # Unsupported data type in create_web_map
        if "unsupported data type" in error_lower:
            return (
                "create_web_map only accepts: 1) File paths (.shp, .geojson), "
                "2) WKT strings (like 'POINT(8 58)'), or 3) GeoDataFrames. "
                "You cannot pass GeoJSON dict objects directly. "
                "Save your data to a file first using save_results with formats=['geojson'], "
                "then use the returned file path in create_web_map layers."
            )
        
        # Missing data argument in save_results
        if "missing" in error_lower and "data" in error_lower:
            return (
                "save_results requires 'data' as a dictionary with a 'geometry' key containing WKT. "
                "Example: save_results(data={'geometry': 'POINT(8 58)', 'status': 'success'}, "
                "filename='myfile', formats=['geojson']). "
                "NEVER pass a string or list directly as data."
            )
        
        # File not found
        if "not found" in error_lower or "no such file" in error_lower:
            hint = "File not found. "
            if self.resource_tracker.saved_files:
                hint += f"Use EXACT paths from saved files: {list(self.resource_tracker.saved_files.values())[:3]}"
            return hint
        
        # Dict type error
        if "dict_type" in error_lower or "valid dictionary" in error_lower:
            return (
                "The 'data' parameter must be a dictionary, not a string or list. "
                "Wrap your data: {'geometry': 'POINT(8 58)', 'status': 'success'}"
            )
        
        # Unexpected keyword argument
        if "unexpected_k" in error_lower or "unexpected keyword" in error_lower:
            return "You passed an unsupported parameter. Check the tool's accepted parameters."
        
        # Parse exception
        if "parseexception" in error_lower or "unknown" in error_lower:
            return (
                "The geometry format is invalid. Use WKT format like 'POINT(8 58)' or 'POLYGON((...))', "
                "not GeoJSON. If you have GeoJSON, save it to a file first."
            )
        
        if "utm" in error_lower and "crs" in error_lower:
            return "Use the EPSG code directly (e.g., EPSG:25832). Don't call get_utm_crs."
        
        if "validation" in error_lower:
            return "Parameter validation failed. Check that all parameters have correct types."
        
        return "Check tool documentation and retry with correct parameters."
    
    def clear_resources(self) -> None:
        self.resource_tracker.clear()
        self.current_context.clear()


def initialize_language_model() -> ChatOpenAI:
    if not AZURE_OPENAI_DEPLOYMENT_NAME:
        raise ValueError("AZURE_OPENAI_DEPLOYMENT_NAME is not set.")
    if not AZURE_OPENAI_API_KEY:
        raise ValueError("AZURE_OPENAI_API_KEY is not set.")
    if not AZURE_OPENAI_ENDPOINT:
        raise ValueError("AZURE_OPENAI_ENDPOINT is not set.")
    if not AZURE_OPENAI_API_VERSION:
        raise ValueError("AZURE_OPENAI_API_VERSION is not set.")
    
    azure_endpoint = f"{AZURE_OPENAI_ENDPOINT.rstrip('/')}/openai/deployments/{AZURE_OPENAI_DEPLOYMENT_NAME}"
    
    return ChatOpenAI(
        model=AZURE_OPENAI_DEPLOYMENT_NAME,
        api_key=SecretStr(AZURE_OPENAI_API_KEY),
        base_url=azure_endpoint,
        temperature=DEFAULT_TEMPERATURE,
        default_headers={"api-key": AZURE_OPENAI_API_KEY},
        default_query={"api-version": AZURE_OPENAI_API_VERSION}
    )


def initialize_mcp_client() -> MultiServerMCPClient:
    return MultiServerMCPClient({
        "gis": {"transport": "streamable_http", "url": MCP_SERVER_URL}
    })


async def load_gis_tools(client: MultiServerMCPClient) -> Optional[List[Any]]:
    try:
        tools = await client.get_tools()
        if tools:
            print(f"✓ Loaded {len(tools)} tools")
        return tools if tools else None
    except Exception as e:
        print(f"Failed to load tools: {e}")
        return None


def extract_agent_response(result: dict) -> str | list:
    messages = result.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg.content
    return "No response generated"


async def run_interactive_session(agent: SmartAgent) -> None:
    rate_limiter = RateLimiter(MAX_REQUESTS_PER_MINUTE, RATE_LIMIT_WINDOW)
    conversation_history = ConversationHistory()
    
    print("=" * 60)
    print("GIS Agent - 'clear' to reset, 'files' to list, 'exit' to quit")
    print("=" * 60)
    print()
    
    while True:
        try:
            query = input("You: ").strip()
            
            if query.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break
            
            if query.lower() == "clear":
                conversation_history.clear()
                agent.clear_resources()
                print("✓ Cleared.\n")
                continue
            
            if query.lower() == "files":
                if agent.resource_tracker.saved_files:
                    print("📁 Files:")
                    for name, path in agent.resource_tracker.saved_files.items():
                        crs = agent.resource_tracker.get_file_crs(name)
                        print(f"   {name}: {path}" + (f" ({crs})" if crs else ""))
                else:
                    print("📁 No files tracked.")
                print()
                continue
            
            if not query:
                continue
            
            agent.update_context_from_message(query)
            enriched_query = InputPreprocessor.enrich_user_message(query, agent.current_context)
            
            detected = []
            if agent.current_context.get('detected_crs'):
                detected.append(f"CRS: {agent.current_context['detected_crs']}")
            if agent.current_context.get('detected_coords'):
                c = agent.current_context['detected_coords']
                detected.append(f"Coords: x={c['x']}, y={c['y']}")
            if detected:
                print(f"📍 {', '.join(detected)}")
            
            conversation_history.add_user_message(enriched_query)
            await rate_limiter.wait_if_needed()
            
            result = await agent.ainvoke({"messages": conversation_history.get_messages()})
            
            for msg in result.get("messages", []):
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    print(f"🔧 Tools: {[tc['name'] for tc in msg.tool_calls]}")
                    for tc in msg.tool_calls:
                        args = json.dumps(tc.get('args', {}), indent=2, ensure_ascii=False)
                        if len(args) > 300:
                            args = args[:300] + "..."
                        print(f"   └─ {tc['name']}: {args}")
            
            response = extract_agent_response(result)
            print(f"Agent: {response}\n")
            conversation_history.add_ai_message(response)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")


async def main() -> None:
    if not AZURE_OPENAI_API_KEY:
        print("Error: AZURE_OPENAI_API_KEY not set.")
        return
    
    set_llm_cache(InMemoryCache())
    llm = initialize_language_model()
    client = initialize_mcp_client()
    
    tools = await load_gis_tools(client)
    if tools is None:
        print("Error: Failed to load tools.")
        return
    
    base_agent = create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)
    smart_agent = SmartAgent(base_agent, max_retries=MAX_RETRIES)
    
    await run_interactive_session(smart_agent)


if __name__ == "__main__":
    asyncio.run(main())