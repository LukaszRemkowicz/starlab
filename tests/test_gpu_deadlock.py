import ast
from pathlib import Path

import starlab.infrastructure.gpu_preview as gpu_preview


def test_worker_never_makes_qt_connections():
    """Qt connections made or undone on the render worker deadlock against the GUI thread.

    PySide holds the GIL during these calls while Qt's connection lock may belong to a GUI
    thread that waits for the GIL, so they are allowed only while the GUI thread prepares.
    """
    source = Path(gpu_preview.__file__).read_text(encoding="utf-8")
    risky = {
        "QOpenGLContext",
        "QOpenGLShaderProgram",
        "QOpenGLVertexArrayObject",
        "addShaderFromSourceCode",
        "removeAllShaders",
        "moveToThread",
    }
    users = set()
    for function in ast.walk(ast.parse(source)):
        if isinstance(function, ast.FunctionDef):
            for call in ast.walk(function):
                if isinstance(call, ast.Call):
                    name = getattr(call.func, "attr", getattr(call.func, "id", ""))
                    if name in risky:
                        users.add(function.name)
    assert users == {"_prepare", "_build_program"}
