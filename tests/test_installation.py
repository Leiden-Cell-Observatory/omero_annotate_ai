"""Test package installation and basic imports with modern package structure."""

import importlib.util
import subprocess
import sys

import pytest


def test_package_import():
    """
    Tests that the main package can be imported.
    This is a simple smoke test to ensure that the package is installed correctly
    and that there are no syntax errors in the `__init__.py` file.
    """
    import omero_annotate_ai

    assert omero_annotate_ai.__version__


def test_core_imports():
    """
    Tests that the core modules can be imported.
    This test ensures that the core modules of the application, `annotation_config`
    and `annotation_pipeline`, can be imported without errors.
    """
    from omero_annotate_ai.core.annotation_config import (
        AnnotationConfig,
        create_default_config,
        load_config,
    )
    from omero_annotate_ai.core.annotation_pipeline import AnnotationPipeline

    assert callable(load_config)
    assert isinstance(AnnotationPipeline, type)

    # Test that we can create instances
    config = create_default_config()
    assert isinstance(config, AnnotationConfig)


def test_omero_functions_import():
    """
    Tests that the OMERO functions can be imported.
    This test ensures that the `omero_functions` and `omero_utils` modules can be
    imported without errors.
    """
    from omero_annotate_ai.omero import omero_functions, omero_utils

    # Test that key functions exist
    assert hasattr(omero_functions, "upload_rois_and_labels")
    assert hasattr(omero_utils, "list_user_tables")


def test_processing_functions_import():
    """
    Tests that the processing functions can be imported.
    This test ensures that the `image_functions` module can be imported without errors.
    """
    from omero_annotate_ai.processing import image_functions

    # Test that key functions exist
    assert hasattr(image_functions, "generate_patch_coordinates")
    assert hasattr(image_functions, "label_to_rois")


def test_public_api():
    """The core is importable from the package top level."""
    import omero_annotate_ai

    for name in ("TrainingSet", "Row", "AnnotationConfig", "create_pipeline"):
        assert hasattr(omero_annotate_ai, name), name


def test_package_imports_without_the_notebooks_extra():
    """Without ipywidgets/IPython the package imports; only the widgets ask for them."""
    code = (
        "import sys\n"
        "sys.modules['ipywidgets'] = sys.modules['IPython'] = None\n"
        "import omero_annotate_ai\n"
        "try:\n"
        "    omero_annotate_ai.create_workflow_widget\n"
        "except ImportError as exc:\n"
        "    assert 'omero-annotate-ai[notebooks]' in str(exc), exc\n"
        "else:\n"
        "    raise SystemExit('widget imported without ipywidgets')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_optional_dependencies():
    """
    Tests the behavior of the package when optional dependencies are missing.
    This test ensures that the application handles the absence of optional
    dependencies, such as `ezomero`, gracefully.
    """
    # Test ezomero import handling
    ezomero_available = importlib.util.find_spec("ezomero") is not None

    # Should be able to import omero functions even without ezomero
    from omero_annotate_ai.omero import omero_functions

    assert hasattr(omero_functions, "upload_rois_and_labels")

    if not ezomero_available:
        # Functions should raise ImportError when ezomero is needed
        from omero_annotate_ai.omero.omero_functions import upload_rois_and_labels

        with pytest.raises(ImportError, match="ezomero is required"):
            upload_rois_and_labels(None, 123, "test.tif")


def test_every_import_is_a_declared_dependency():
    """The development environment has more than a user's: a package that is only
    there by chance breaks ``pip install omero-annotate-ai``."""
    import ast
    import re
    import tomllib
    from pathlib import Path

    root = Path(__file__).parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]
    extras = project["optional-dependencies"]

    def names(requirements):
        found = (re.match(r"[\w.-]+", r) for r in requirements)
        return {m.group().lower().replace("-", "_") for m in found if m}

    # Import names that differ from the package's, or come with another package.
    package = {
        "PIL": "pillow",
        "cv2": "opencv_python_headless",
        "dotenv": "python_dotenv",
        "yaml": "pyyaml",
        "skimage": "scikit_image",
        "omero": "ezomero",
        "Ice": "ezomero",
        "vispy": "napari",
        "IPython": "ipywidgets",
    }
    extra_of = {"app": "app", "widgets": "notebooks", "napari_plugin": "napari"}
    source = root / "src" / "omero_annotate_ai"
    missing = set()
    for path in source.rglob("*.py"):
        part = path.relative_to(source).parts[0]
        declared = names(project["dependencies"] + extras.get(extra_of.get(part), []))
        if part == "napari_plugin":
            declared.add("napari")  # brought by micro-SAM
        # Only the top level: what is imported inside a function may be optional.
        for node in ast.parse(path.read_text("utf-8")).body:
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules = [node.module]
            else:
                continue
            for module in (m.split(".")[0] for m in modules):
                name = package.get(module, module)
                own = module in sys.stdlib_module_names or module == source.name
                if not own and name not in declared:
                    missing.add((name, part))
    assert not missing
