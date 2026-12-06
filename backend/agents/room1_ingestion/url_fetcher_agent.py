"""
Room 1 (Data Ingestion) - Agent 1.2: URL Fetcher Agent
Specialist agent for fetching and parsing structured data (CSV, JSON, HTML tables, XML)
from remote HTTP/HTTPS endpoints with retry policies and response size limits.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import io
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import requests

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class URLFetcherAgent(DataMateAgent):
    """
    Room 1: Remote Ingestion Specialist.
    Retrieves web resources via HTTP/HTTPS, auto-detects format from headers and extensions,
    enforces a 50 MB response limit, applies exponential backoff for transient failures,
    and returns parsed artifacts inside the standard DataMate envelope.
    """

    def __init__(
        self,
        name: str = "URLFetcherAgent",
        role: str = "Remote Ingestion Specialist",
        room: str = "Room 1 (Ingestion)",
        max_size_mb: float = 50.0,
        timeout: int = 10,
        max_retries: int = 3,
    ):
        super().__init__(name=name, role=role, room=room)
        self.max_size_mb = max_size_mb
        self.timeout = timeout
        self.max_retries = max_retries

    def validate_url(self, url: str) -> str:
        """
        Validate URL format and protocol. Only http:// and https:// are supported.
        """
        if not isinstance(url, str) or not url.strip():
            raise ValueError("URL must be a non-empty string.")

        clean_url = url.strip()
        lower_url = clean_url.lower()
        if not (lower_url.startswith("http://") or lower_url.startswith("https://")):
            raise ValueError(
                f"Invalid URL protocol: '{clean_url}'. Only http:// and https:// endpoints are supported."
            )
        return clean_url

    def detect_format(self, content_type: Optional[str], url: str) -> str:
        """
        Detect payload format from Content-Type header first, then URL extension.
        Supported formats: 'json', 'csv', 'html', 'xml'.
        """
        ct = (content_type or "").lower()
        if "application/json" in ct or "text/json" in ct:
            return "json"
        if "text/csv" in ct or "application/csv" in ct or "comma-separated-values" in ct:
            return "csv"
        if "text/html" in ct or "application/xhtml+xml" in ct:
            return "html"
        if "text/xml" in ct or "application/xml" in ct:
            return "xml"

        # Fallback to URL path extension
        parsed_url = urllib.parse.urlparse(url)
        path = parsed_url.path.lower()
        if path.endswith(".json"):
            return "json"
        if path.endswith(".csv"):
            return "csv"
        if path.endswith(".html") or path.endswith(".htm"):
            return "html"
        if path.endswith(".xml"):
            return "xml"

        raise ValueError(
            f"Unable to auto-detect supported format for URL '{url}' with Content-Type '{content_type}'. "
            f"Supported formats: json, csv, html, xml."
        )

    def fetch_with_retries(self, url: str) -> str:
        """
        Fetch resource using requests with exponential backoff for connection errors and 5xx.
        4xx client errors are raised immediately without retrying.
        Enforces a 50 MB response size cap.
        """
        max_bytes = int(self.max_size_mb * 1024 * 1024)
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                resp = requests.get(url, timeout=self.timeout, stream=True)

                # 4xx client errors: raise immediately, DO NOT retry
                if 400 <= resp.status_code < 500:
                    resp.raise_for_status()

                # 5xx server errors: retry if attempts remain
                if resp.status_code >= 500:
                    if attempt < self.max_retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                    resp.raise_for_status()

                # Check Content-Length header if provided
                cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
                if cl:
                    try:
                        if int(cl) > max_bytes:
                            raise ValueError(
                                f"Response size ({cl} bytes) exceeds maximum allowed limit of {self.max_size_mb} MB."
                            )
                    except ValueError as ve:
                        if "exceeds maximum allowed limit" in str(ve):
                            raise

                # Read body content with size capping
                if hasattr(resp, "iter_content") and callable(resp.iter_content):
                    body_chunks = []
                    total_bytes = 0
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                raise ValueError(
                                    f"Response body exceeded maximum allowed limit of {self.max_size_mb} MB while streaming."
                                )
                            body_chunks.append(chunk)

                    raw_data = b"".join(body_chunks)
                    encoding = getattr(resp, "encoding", None) or "utf-8"
                    try:
                        text = raw_data.decode(encoding)
                    except Exception:
                        text = raw_data.decode("utf-8", errors="replace")
                else:
                    text = getattr(resp, "text", "")
                    if len(text.encode("utf-8")) > max_bytes:
                        raise ValueError(
                            f"Response body exceeded maximum allowed limit of {self.max_size_mb} MB."
                        )

                content_type = resp.headers.get("Content-Type", "") if hasattr(resp, "headers") and resp.headers else ""
                return text, content_type

            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as net_err:
                last_error = net_err
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise net_err
            except requests.exceptions.HTTPError as http_err:
                raise http_err

        if last_error:
            raise last_error
        raise RuntimeError("Unexpected failure during URL retrieval.")

    def parse_payload(self, text: str, fmt: str) -> Union[pd.DataFrame, Dict[str, Any], List[Any]]:
        """
        Parse raw response body according to format:
        - 'json' -> dict or list
        - 'csv'  -> pd.DataFrame
        - 'html' -> first table as pd.DataFrame
        - 'xml'  -> dict-like tree representation
        """
        if fmt == "json":
            return json.loads(text)

        if fmt == "csv":
            return pd.read_csv(io.StringIO(text))

        if fmt == "html":
            tables = pd.read_html(io.StringIO(text))
            if not tables:
                raise ValueError("No HTML tables found in response.")
            return tables[0]

        if fmt == "xml":
            root = ET.fromstring(text)
            return self._xml_to_dict(root)

        raise ValueError(f"Unsupported format '{fmt}'. Supported: json, csv, html, xml.")

    def _xml_to_dict(self, element: ET.Element) -> Dict[str, Any]:
        """
        Recursively serialize xml.etree.ElementTree to a dictionary.
        """
        node: Dict[str, Any] = {}
        if element.attrib:
            node["@attributes"] = dict(element.attrib)

        text = element.text.strip() if element.text else ""
        children = list(element)

        if not children:
            if node:
                if text:
                    node["#text"] = text
                return node
            return text

        child_dict: Dict[str, Any] = {}
        for child in children:
            child_res = self._xml_to_dict(child)
            if child.tag in child_dict:
                if not isinstance(child_dict[child.tag], list):
                    child_dict[child.tag] = [child_dict[child.tag]]
                child_dict[child.tag].append(child_res)
            else:
                child_dict[child.tag] = child_res

        node.update(child_dict)
        if text:
            node["#text"] = text
        return {element.tag: node}

    def execute(
        self,
        url: Optional[str] = None,
        format: str = "auto",
        task: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute URL ingestion task.

        Args:
            url: Target web URL (http:// or https://).
            format: Expected format ('auto', 'json', 'csv', 'html', 'xml').
            task: Task string or URL for dispatcher compatibility.

        Returns:
            Dict[str, Any]: Standard DataMateAgent execution envelope with parsed artifact in `output`.
        """
        target = url or task or kwargs.get("url")
        clean_url = self.validate_url(target)

        target_format = (format or "auto").strip().lower()
        if target_format not in ("auto", "json", "csv", "html", "xml"):
            raise ValueError(
                f"Unsupported format '{format}'. Supported formats: auto, json, csv, html, xml."
            )

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"URL: {clean_url} | Format: {target_format}",
        )

        try:
            # Fetch with size cap and retry policy
            raw_text, content_type = self.fetch_with_retries(clean_url)

            # Resolve format
            if target_format == "auto":
                resolved_format = self.detect_format(content_type, clean_url)
            else:
                resolved_format = target_format

            # Parse content
            parsed_output = self.parse_payload(raw_text, resolved_format)

            latency_ms = (time.perf_counter() - start_time) * 1000.0

            log.output = f"Successfully fetched and parsed '{resolved_format}' from '{clean_url}'"
            log.status = "SUCCESS"
            log.latency_ms = latency_ms
            log.evaluation_score = self.evaluate_execution(log)
            self.history.append(log)

            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": log.status,
                "output": parsed_output,
                "format": resolved_format,
                "latency_ms": round(latency_ms, 2),
                "tools_used": len(log.tool_calls),
                "evaluation_score": log.evaluation_score,
            }

        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            log.status = "FAILED"
            log.output = str(e)
            log.latency_ms = latency_ms
            log.evaluation_score = 0.0
            self.history.append(log)
            raise e
