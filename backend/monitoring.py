"""Prometheus metrics for ParkVision AI, scraped from GET /metrics and shown in Grafana."""
import hmac
import os
import time

import psutil
from fastapi import Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS = Counter("parkvision_requests_total", "API requests", ["endpoint", "status"])
LATENCY = Histogram(
    "parkvision_request_seconds", "Response time", ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
QUESTIONS = Counter("parkvision_questions_total", "Chat questions submitted")
TOKENS = Counter("parkvision_llm_tokens_total", "Groq tokens used", ["type"])
COST = Counter("parkvision_llm_cost_usd_total", "Estimated Groq cost in USD")
CONFIDENCE = Histogram(
    "parkvision_detection_confidence", "Confidence of each detected space",
    buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
SPACES = Counter("parkvision_spaces_detected_total", "Spaces detected", ["status"])
EMPTY_IMAGES = Counter("parkvision_empty_detections_total", "Images with no space found")

RAG_QUERIES = Counter("parkvision_rag_queries_total", "Document searches", ["result"])
RAG_LATENCY = Histogram("parkvision_rag_retrieval_seconds", "Document search time",
                        buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5))
RAG_SCORE = Histogram("parkvision_rag_top_score", "BM25 score of the best chunk",
                      buckets=(2, 3, 4, 6, 8, 12, 20))
for _result in ("hit", "miss"):
    RAG_QUERIES.labels(_result)

# Own gauges because prometheus_client's process_* metrics do not work on Windows.
_process = psutil.Process()
CPU = Gauge("parkvision_cpu_percent", "Backend CPU, percent of the whole machine")
CPU.set_function(lambda: _process.cpu_percent() / psutil.cpu_count())
MEMORY = Gauge("parkvision_memory_bytes", "Backend resident memory")
MEMORY.set_function(lambda: _process.memory_info().rss)

# Create the series at zero so Grafana shows 0 instead of "No data".
for _type in ("prompt", "completion"):
    TOKENS.labels(_type)
for _endpoint in ("/chat", "/detect"):
    REQUESTS.labels(_endpoint, "200")


def record_usage(usage):
    if usage is None:
        return
    TOKENS.labels("prompt").inc(usage.prompt_tokens)
    TOKENS.labels("completion").inc(usage.completion_tokens)
    # Set these from Groq's pricing page; cost stays 0 until you do.
    COST.inc(
        usage.prompt_tokens / 1e6 * float(os.getenv("GROQ_INPUT_PRICE_PER_M", "0"))
        + usage.completion_tokens / 1e6 * float(os.getenv("GROQ_OUTPUT_PRICE_PER_M", "0"))
    )


_rag_duration = None
_rag_docs = None


def record_rag(duration_seconds: float, doc_count: int):
    if _rag_duration is not None:
        _rag_duration.record(duration_seconds)
    if _rag_docs is not None:
        _rag_docs.record(doc_count)


def _setup_otel(app):
    """Push FastAPI, Groq LLM, PyMongo, system, and ParkVision/RAG metrics to Grafana Cloud."""
    global _rag_duration, _rag_docs
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint or "<region>" in endpoint:
        return None
    try:
        from opentelemetry import metrics, trace
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.metrics import Observation
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from prometheus_client import REGISTRY
    except ImportError as error:
        print(f"OpenTelemetry packages unavailable, skipping OTLP export: {error}")
        return None

    resource = Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "genai-backend")})
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(tracer_provider)
    FastAPIInstrumentor.instrument_app(app)

    reader = PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=15000)
    meter_provider = MeterProvider(resource=resource, metric_readers=[reader])
    metrics.set_meter_provider(meter_provider)

    # Optional OpenLLMetry / system / DB auto-instrumentation
    for label, mod_name, cls_name in (
        ("Groq LLM", "opentelemetry.instrumentation.groq", "GroqInstrumentor"),
        ("System metrics", "opentelemetry.instrumentation.system_metrics", "SystemMetricsInstrumentor"),
        ("PyMongo", "opentelemetry.instrumentation.pymongo", "PyMongoInstrumentor"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            getattr(mod, cls_name)().instrument()
            print(f"OTel {label} instrumentation enabled")
        except Exception as error:
            print(f"OTel {label} instrumentation skipped: {error}")

    # Custom RAG histograms requested for Grafana Cloud
    rag_meter = metrics.get_meter("rag")
    _rag_duration = rag_meter.create_histogram(
        "rag_retrieval_duration_seconds",
        unit="s",
        description="Time taken to retrieve documents from the knowledge base",
    )
    _rag_docs = rag_meter.create_histogram(
        "rag_documents_retrieved",
        unit="1",
        description="Number of document chunks retrieved per search",
    )

    meter = metrics.get_meter("parkvision.ai")

    def _observe_prom(name, sample_suffix="", drop_labels=()):
        def cb(_options):
            out = []
            for family in REGISTRY.collect():
                if family.name != name:
                    continue
                for s in family.samples:
                    if sample_suffix and not s.name.endswith(sample_suffix):
                        continue
                    attrs = {k: v for k, v in s.labels.items() if k not in drop_labels}
                    out.append(Observation(s.value, attrs))
            return out
        return cb

    meter.create_observable_counter("parkvision_requests_total", [_observe_prom("parkvision_requests", "_total")], description="API requests")
    meter.create_observable_counter("parkvision_questions_total", [_observe_prom("parkvision_questions", "_total")], description="Chat questions submitted")
    meter.create_observable_counter("parkvision_llm_tokens_total", [_observe_prom("parkvision_llm_tokens", "_total")], description="Groq tokens used")
    meter.create_observable_counter("parkvision_llm_cost_usd_total", [_observe_prom("parkvision_llm_cost_usd", "_total")], description="Estimated Groq cost in USD")
    meter.create_observable_counter("parkvision_spaces_detected_total", [_observe_prom("parkvision_spaces_detected", "_total")], description="Spaces detected")
    meter.create_observable_counter("parkvision_empty_detections_total", [_observe_prom("parkvision_empty_detections", "_total")], description="Images with no space found")
    meter.create_observable_counter("parkvision_rag_queries_total", [_observe_prom("parkvision_rag_queries", "_total")], description="Document searches")
    meter.create_observable_gauge("parkvision_cpu_percent", [_observe_prom("parkvision_cpu_percent")], description="Backend CPU percent")
    meter.create_observable_gauge("parkvision_memory_bytes", [_observe_prom("parkvision_memory_bytes")], description="Backend resident memory bytes")
    meter.create_observable_gauge("parkvision_request_seconds_sum", [_observe_prom("parkvision_request_seconds", "_sum")], description="Cumulative request duration seconds")
    meter.create_observable_gauge("parkvision_request_seconds_count", [_observe_prom("parkvision_request_seconds", "_count")], description="Request duration count")
    meter.create_observable_gauge("parkvision_rag_retrieval_seconds_sum", [_observe_prom("parkvision_rag_retrieval_seconds", "_sum")], description="Cumulative RAG retrieval duration seconds")
    meter.create_observable_gauge("parkvision_rag_top_score_sum", [_observe_prom("parkvision_rag_top_score", "_sum")], description="Cumulative RAG top BM25 score")
    meter.create_observable_gauge("parkvision_detection_confidence_sum", [_observe_prom("parkvision_detection_confidence", "_sum")], description="Cumulative detection confidence")
    meter.create_observable_gauge("parkvision_detection_confidence_count", [_observe_prom("parkvision_detection_confidence", "_count")], description="Detection confidence count")

    print(f"OpenTelemetry OTLP export enabled -> {endpoint} (service={os.getenv('OTEL_SERVICE_NAME', 'genai-backend')})")
    return meter_provider


def setup(app):
    @app.middleware("http")
    async def track(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "other")
            if endpoint in ("/chat", "/detect") and request.method == "POST":
                REQUESTS.labels(endpoint, str(status)).inc()
                LATENCY.labels(endpoint).observe(time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request):
        token = os.getenv("METRICS_TOKEN", "")
        if token and not hmac.compare_digest(request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()):
            return Response(status_code=401)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    _setup_otel(app)
