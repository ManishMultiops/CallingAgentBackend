"""
ASGI config for calling_agent project.

It exposes the ASGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/4.2/howto/deployment/asgi/
"""

import os

from django.core.asgi import get_asgi_application
from starlette.applications import Starlette
from starlette.routing import Mount, WebSocketRoute
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "calling_agent.settings")

django_asgi_app = get_asgi_application()

from calls.realtime_pipeline import realtime_call_websocket  # noqa: E402

# Configure CORS for WebSocket connections
websocket_middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Allow all origins for WebSocket
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["*"]
    ),
]

application = Starlette(
    debug=True,  # Enable debug mode for better error handling
    routes=[
        WebSocketRoute(
            "/api/calls/realtime/{call_id}/", 
            realtime_call_websocket,
            middleware=websocket_middleware
        ),
        Mount("/", app=django_asgi_app),
    ]
)
