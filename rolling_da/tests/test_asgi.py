import importlib

from django.contrib.staticfiles.handlers import ASGIStaticFilesHandler

import project.asgi


def test_debug_asgi_application_serves_static_files(settings):
    settings.DEBUG = True

    module = importlib.reload(project.asgi)

    assert isinstance(module.application, ASGIStaticFilesHandler)
