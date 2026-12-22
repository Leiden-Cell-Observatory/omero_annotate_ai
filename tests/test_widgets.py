"""Tests for widget modules."""

import importlib
import importlib.util
import subprocess
import sys
from unittest.mock import Mock, patch

import pytest

from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.core.annotation_config import SessionRecord
from omero_annotate_ai.events import SessionStarted, UnitCommitted, UploadFailed
from omero_annotate_ai.rows import Row
from omero_annotate_ai.trainingset import TrainingSet, TrainingSetSummary, summarize
from tests.fakes import image_mask, omero_set

# Test imports with fallbacks for missing dependencies
try:
    from omero_annotate_ai.widgets.omero_connection_widget import OMEROConnectionWidget
    from omero_annotate_ai.widgets.workflow_widget import (
        NewTrainingSet,
        OpenTrainingSet,
        WorkflowWidget,
        open_or_create,
        render_summary,
    )

    WIDGETS_AVAILABLE = True
except ImportError:
    WIDGETS_AVAILABLE = False


@pytest.mark.unit
@pytest.mark.skipif(not WIDGETS_AVAILABLE, reason="Widget dependencies not available")
class TestOMEROConnectionWidget:
    """Test OMERO connection widget functionality."""

    @patch("omero_annotate_ai.widgets.omero_connection_widget.widgets")
    @patch("omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection")
    def test_widget_initialization(self, mock_connection_class, mock_widgets):
        """
        Tests the initialization of the OMEROConnectionWidget.
        This test ensures that the widget is correctly initialized and that the
        connection attribute is None.
        """
        # Mock ipywidgets components
        mock_widgets.Text.return_value = Mock()
        mock_widgets.Password.return_value = Mock()
        mock_widgets.IntText.return_value = Mock()
        mock_widgets.Checkbox.return_value = Mock()
        mock_widgets.Button.return_value = Mock()
        # Mock Output widget with context manager support
        mock_output = Mock()
        mock_output.__enter__ = Mock(return_value=mock_output)
        mock_output.__exit__ = Mock(return_value=None)
        mock_widgets.Output.return_value = mock_output
        mock_widgets.VBox.return_value = Mock()

        # Mock connection manager
        mock_conn_manager = Mock()
        # No known servers
        mock_conn_manager.known_servers.return_value = []
        # Mock load_config_files to return None
        mock_conn_manager.load_config_files.return_value = None
        mock_connection_class.return_value = mock_conn_manager

        widget = OMEROConnectionWidget()

        assert widget is not None
        assert hasattr(widget, "connection")
        assert widget.connection is None

    @patch("omero_annotate_ai.widgets.omero_connection_widget.widgets")
    @patch("omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection")
    def test_connect_button_callback(self, mock_connection_class, mock_widgets):
        """
        Tests the callback of the connect button.
        This test ensures that the `_on_connect_click` method correctly calls the
        `connect` method of the `SimpleOMEROConnection` class with the expected
        parameters.
        """
        # Mock widgets
        mock_host_widget = Mock()
        mock_host_widget.value = "localhost"
        mock_user_widget = Mock()
        mock_user_widget.value = "testuser"
        mock_password_widget = Mock()
        mock_password_widget.value = "testpass"
        mock_port_widget = Mock()
        mock_port_widget.value = 4064

        mock_widgets.Text.return_value = mock_host_widget
        mock_widgets.Password.return_value = mock_password_widget
        mock_widgets.IntText.return_value = mock_port_widget
        mock_widgets.Checkbox.return_value = Mock()
        mock_widgets.Button.return_value = Mock()
        # Mock Output widget with context manager support
        mock_output = Mock()
        mock_output.__enter__ = Mock(return_value=mock_output)
        mock_output.__exit__ = Mock(return_value=None)
        mock_widgets.Output.return_value = mock_output
        mock_widgets.VBox.return_value = Mock()

        # Mock connection manager
        mock_conn_manager = Mock()
        mock_conn = Mock()
        mock_conn_manager.connect.return_value = mock_conn
        mock_conn_manager.create_connection_from_config.return_value = mock_conn
        # No known servers
        mock_conn_manager.known_servers.return_value = []
        # Mock load_config_files to return None
        mock_conn_manager.load_config_files.return_value = None
        mock_connection_class.return_value = mock_conn_manager

        widget = OMEROConnectionWidget()
        widget.host_widget = mock_host_widget
        widget.user_widget = mock_user_widget
        widget.password_widget = mock_password_widget
        widget.port_widget = mock_port_widget

        # Simulate connect button click
        widget._connect(Mock())

        assert widget.connection == mock_conn
        # Check that create_connection_from_config was called instead of direct connect
        mock_conn_manager.create_connection_from_config.assert_called_once()

    @patch("omero_annotate_ai.widgets.omero_connection_widget.widgets")
    @patch("omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection")
    def test_connect_failure(self, mock_connection_class, mock_widgets):
        """
        Tests the handling of a connection failure.
        This test ensures that the widget correctly handles a connection failure
        and that the connection attribute remains None.
        """
        # Mock widgets
        widget_mocks = {
            "Text": Mock(),
            "Password": Mock(),
            "IntText": Mock(),
            "Checkbox": Mock(),
            "Button": Mock(),
            "Output": Mock(),
            "VBox": Mock(),
        }

        # Set up context manager support for Output widget
        widget_mocks["Output"].__enter__ = Mock(return_value=widget_mocks["Output"])
        widget_mocks["Output"].__exit__ = Mock(return_value=None)

        for widget_type, mock_widget in widget_mocks.items():
            setattr(mock_widgets, widget_type, Mock(return_value=mock_widget))

        # Mock connection failure
        mock_conn_manager = Mock()
        mock_conn_manager.connect.return_value = None
        mock_conn_manager.create_connection_from_config.return_value = (
            None  # Simulate connection failure
        )
        # No known servers
        mock_conn_manager.known_servers.return_value = []
        # Mock load_config_files to return None
        mock_conn_manager.load_config_files.return_value = None
        mock_connection_class.return_value = mock_conn_manager

        widget = OMEROConnectionWidget()
        widget.host_widget = Mock(value="localhost")
        widget.user_widget = Mock(value="user")
        widget.password_widget = Mock(value="pass")
        widget.port_widget = Mock(value=4064)

        widget._connect(Mock())

        assert widget.connection is None

    @patch("omero_annotate_ai.widgets.omero_connection_widget.widgets")
    @patch("omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection")
    def test_load_from_env(self, mock_connection_class, mock_widgets):
        """
        Tests loading connection parameters from environment variables.
        This test ensures that the widget correctly loads the connection parameters
        from the environment variables.
        """
        # Mock widgets
        widget_mocks = {}
        for widget_type in [
            "Text",
            "Password",
            "IntText",
            "Checkbox",
            "Button",
            "Output",
            "VBox",
        ]:
            widget_mocks[widget_type] = Mock()
            # Set up context manager support for Output widget
            if widget_type == "Output":
                widget_mocks[widget_type].__enter__ = Mock(
                    return_value=widget_mocks[widget_type]
                )
                widget_mocks[widget_type].__exit__ = Mock(return_value=None)
            setattr(
                mock_widgets, widget_type, Mock(return_value=widget_mocks[widget_type])
            )

        # Mock connection manager
        mock_conn_manager = Mock()
        # No known servers
        mock_conn_manager.known_servers.return_value = []
        # Mock load_config_files to return environment-based config
        mock_conn_manager.load_config_files.return_value = {
            "host": "env_host",
            "username": "env_user",
            "port": "4064",
        }
        mock_connection_class.return_value = mock_conn_manager

        with patch("os.getenv") as mock_getenv:
            mock_getenv.side_effect = lambda key, default=None: {
                "OMERO_HOST": "env_host",
                "OMERO_USER": "env_user",
                "OMERO_PORT": "4064",
            }.get(key, default)

            OMEROConnectionWidget()

            # Check that the widget's fields were populated from config
            # Note: The actual population happens during widget initialization
            # through _load_existing_config method


@pytest.mark.unit
@pytest.mark.skipif(not WIDGETS_AVAILABLE, reason="Widget dependencies not available")
class TestOMEROConnectionWidgetCredentials:
    """Test how the connection widget handles credentials.

    These tests use the REAL ipywidgets classes and mock only the connection
    manager. TestOMEROConnectionWidget above mocks ``widgets`` wholesale, which
    means it cannot catch bugs in how the widgets are wired together.
    """

    @pytest.fixture
    def conn_manager(self):
        """A connection manager with no saved state."""
        manager = Mock()
        manager.known_servers.return_value = []
        manager.load_config_files.return_value = {}
        return manager

    @pytest.fixture
    def widget(self, conn_manager):
        with patch(
            "omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection",
            return_value=conn_manager,
        ):
            yield OMEROConnectionWidget()

    def test_a_saved_login_connects_without_a_password(self, conn_manager):
        from omero_annotate_ai.omero.simple_connection import KnownServer
        from omero_annotate_ai.omero.tokens import SavedLogin

        login = SavedLogin("omero.example.org", None, "alice", "abc-123")
        server = KnownServer("omero.example.org", 4064, "alice", "lab", login)
        conn_manager.known_servers.side_effect = [[server], []]
        module = "omero_annotate_ai.widgets.omero_connection_widget"
        with (
            patch(f"{module}.SimpleOMEROConnection", return_value=conn_manager),
            patch(f"{module}.login_for", return_value=login) as login_for,
        ):
            widget = OMEROConnectionWidget()
            assert widget.server_dropdown.value == server  # the newest, filled in
            assert widget.host_widget.value == "omero.example.org"
            assert widget.password_widget.placeholder == "not needed: saved login"

            widget.connect_button.click()  # no password typed
        login_for.assert_called_once_with("omero.example.org", "alice", 4064)
        conn_manager.connect_saved.assert_called_once_with(login)
        conn_manager.create_connection_from_config.assert_not_called()
        assert widget.connection is conn_manager.connect_saved.return_value

        widget.forget_button.click()
        conn_manager.forget_server.assert_called_once_with(server)
        assert widget.server_dropdown.value is None
        assert widget.host_widget.value == ""

    def test_without_a_saved_login_the_password_is_required(self, widget, conn_manager):
        widget.host_widget.value = "omero.example.org"
        widget.username_widget.value = "alice"
        with patch(
            "omero_annotate_ai.widgets.omero_connection_widget.login_for",
            return_value=None,
        ):
            widget.connect_button.click()
        conn_manager.connect_saved.assert_not_called()
        conn_manager.create_connection_from_config.assert_not_called()

    def test_remember_is_passed_with_the_password_login(self, widget, conn_manager):
        widget.host_widget.value = "omero.example.org"
        widget.username_widget.value = "alice"
        widget.password_widget.value = "pw"
        assert widget.remember_widget.value  # on by default
        widget.connect_button.click()
        config = conn_manager.create_connection_from_config.call_args.args[0]
        assert config["remember"] is True

    def test_widget_builds_with_real_ipywidgets(self, widget):
        """The widget tree is constructed and the input fields are all in it."""
        assert widget.main_widget is not None
        assert widget.connection is None

        def flatten(box):
            for child in getattr(box, "children", ()):
                yield child
                yield from flatten(child)

        descendants = list(flatten(widget.main_widget))
        assert widget.password_widget in descendants
        assert widget.port_widget in descendants
        assert widget.host_widget in descendants

    def test_no_keychain_controls(self, widget):
        """Passwords are never stored, so there is nothing to save or load."""
        for name in (
            "save_password_widget",
            "expire_widget",
            "load_keychain_button",
            "_load_from_keychain",
            "_keychain_password",
        ):
            assert not hasattr(widget, name)
        config = widget.get_config()
        assert "save_password" not in config
        assert "expire_hours" not in config

    def test_a_session_key_needs_no_username_or_password(self, conn_manager):
        conn_manager.known_servers.return_value = []
        conn_manager.create_connection_from_config.return_value = Mock()
        with patch(
            "omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection",
            return_value=conn_manager,
        ):
            widget = OMEROConnectionWidget()
        widget.host_widget.value = "omero.example.org"
        widget.session_key_widget.value = "abc-123"

        widget._connect(None)

        config = conn_manager.create_connection_from_config.call_args.args[0]
        assert config["session_key"] == "abc-123" and not config["username"]
        assert widget.connection is not None
        assert widget.session_key_widget.value == ""

    def test_a_known_server_fills_everything_but_the_password(self, conn_manager):
        from omero_annotate_ai.omero.simple_connection import KnownServer

        server = KnownServer("omero.example.org", 6064, "alice", "lab", None)
        conn_manager.known_servers.return_value = [server]
        conn_manager.load_config_files.return_value = {"host": "other.org"}
        with patch(
            "omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection",
            return_value=conn_manager,
        ):
            widget = OMEROConnectionWidget()
        assert widget.server_dropdown.value is None  # the form is another server
        widget.password_widget.value = "typed-for-another-server"

        widget.server_dropdown.value = server

        assert widget.host_widget.value == "omero.example.org"
        assert widget.username_widget.value == "alice"
        assert widget.group_widget.value == "lab"
        assert widget.port_widget.value == 6064
        assert widget.password_widget.value == ""
        assert widget.password_widget.placeholder == "Enter password"

    def test_no_show_password_toggle(self, widget):
        """The plaintext show-password toggle must not come back."""
        assert not hasattr(widget, "show_password_widget")
        assert not hasattr(widget, "_toggle_password_visibility")

    def test_password_not_auto_loaded_on_construction(self, conn_manager):
        """Constructing the widget pre-fills everything but the password."""
        conn_manager.load_config_files.return_value = {
            "host": "omero.example.org",
            "username": "alice",
            "source": ".env file",
        }

        with patch(
            "omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection",
            return_value=conn_manager,
        ):
            widget = OMEROConnectionWidget()

        assert widget.password_widget.value == ""
        # host/username are still pre-populated, only the secret is withheld
        assert widget.host_widget.value == "omero.example.org"
        assert widget.username_widget.value == "alice"

    def test_config_with_missing_host_does_not_crash(self, conn_manager):
        """A .env with USER_NAME but no HOST yields host=None, which must not raise."""
        conn_manager.load_config_files.return_value = {
            "host": None,
            "username": "alice",
            "group": None,
            "source": ".env file",
        }

        with patch(
            "omero_annotate_ai.widgets.omero_connection_widget.SimpleOMEROConnection",
            return_value=conn_manager,
        ):
            widget = OMEROConnectionWidget()

        assert widget.host_widget.value == ""
        assert widget.username_widget.value == "alice"

    def test_get_config_omits_password_by_default(self, widget):
        """get_config() must not hand back the plaintext password."""
        widget.host_widget.value = "omero.example.org"
        widget.username_widget.value = "alice"
        widget.password_widget.value = "s3cret"

        config = widget.get_config()
        assert "password" not in config
        assert config["host"] == "omero.example.org"

        config = widget.get_config(include_password=True)
        assert config["password"] == "s3cret"

    def test_password_is_not_stripped(self, widget):
        """Whitespace can be part of a password and must survive verbatim."""
        widget.password_widget.value = "  pa ss  "

        assert widget._get_widget_config()["password"] == "  pa ss  "

    def test_port_is_included_in_config(self, widget):
        """The port field is wired into the config the manager receives."""
        assert widget.port_widget.value == widget.DEFAULT_PORT

        widget.port_widget.value = 6064
        assert widget._get_widget_config()["port"] == 6064

    def test_connect_closes_previous_connection(self, widget, conn_manager):
        """Reconnecting must not leak the previous gateway."""
        first, second = Mock(), Mock()
        conn_manager.create_connection_from_config.side_effect = [first, second]

        widget.host_widget.value = "omero.example.org"
        widget.username_widget.value = "alice"
        widget.password_widget.value = "s3cret"

        widget._connect(Mock())
        assert widget.connection is first

        widget.password_widget.value = "s3cret"  # cleared after each attempt
        widget._connect(Mock())
        first.close.assert_called_once()
        assert widget.connection is second

    @pytest.mark.parametrize("result", ["ok", "none", "raises"])
    def test_password_field_cleared_after_connect(self, widget, conn_manager, result):
        """The typed password never stays in the widget model after Connect."""
        if result == "raises":
            conn_manager.create_connection_from_config.side_effect = RuntimeError("x")
        else:
            conn_manager.create_connection_from_config.return_value = (
                Mock() if result == "ok" else None
            )
        widget.host_widget.value = "omero.example.org"
        widget.username_widget.value = "alice"
        widget.password_widget.value = "s3cret"

        widget._connect(Mock())

        assert widget.password_widget.value == ""

    @pytest.mark.parametrize(
        "host", ["wss://omero.example.org/omero-ws", "ws://omero.example.org/omero-ws"]
    )
    def test_url_host_sends_no_port_and_stays_encrypted(self, widget, host):
        widget.secure_widget.value = False
        widget.host_widget.value = host

        config = widget._get_widget_config()
        assert config["port"] is None
        assert config["secure"] is True
        assert widget.port_widget.disabled and widget.secure_widget.disabled

    def test_plain_host_keeps_port_and_secure_choice(self, widget):
        widget.host_widget.value = "wss://omero.example.org/omero-ws"
        widget.host_widget.value = "omero.example.org"
        widget.secure_widget.value = False

        config = widget._get_widget_config()
        assert config["port"] == widget.DEFAULT_PORT
        assert config["secure"] is False
        assert not widget.port_widget.disabled


@pytest.mark.skipif(not WIDGETS_AVAILABLE, reason="Widget dependencies not available")
@pytest.mark.unit
class TestWorkflowWidget:
    """New / Open training set, resets, summary, progress and notes."""

    @staticmethod
    def _conn(containers=()):
        """A connection with one group (ID 3) and user 1 in it."""
        conn = Mock()
        conn.isAdmin.return_value = False
        group = Mock()
        group.getName.return_value = "lab"
        group.getId.return_value = 3
        group.groupSummary.return_value = ([], [])
        conn.getGroupsMemberOf.return_value = [group]
        conn.getEventContext.return_value.groupId = 3
        conn.getUserId.return_value = 1
        conn.getObject.return_value = group
        conn.getObjects.return_value = list(containers)
        return conn

    @staticmethod
    def _container(cid, name):
        container = Mock()
        container.getId.return_value = cid
        container.getName.return_value = name
        return container

    def test_new_request_builds_a_fresh_config_from_the_form(self, tmp_path):
        widget = WorkflowWidget(self._conn(), home=tmp_path)
        widget.channels.set_channels(["DAPI", "GFP"])
        widget.name.value = "nuclei"
        widget.channel.value = 1
        widget.counts["validation"].value = 3
        widget.seed.value = "42"
        widget.storage.value = "local"

        request = widget.request()

        assert isinstance(request, NewTrainingSet)
        config = request.config
        assert config.name == "nuclei"
        assert config.label_channel() == 1
        assert config.training.validate_n == 3
        assert config.split.seed == 42
        assert config.storage == "local"
        assert widget.get_config() is not config  # a copy every time

    def test_plane_modes_and_patches_reach_the_config(self, tmp_path):
        widget = WorkflowWidget(self._conn(), home=tmp_path)
        assert widget.timepoints.n_random.disabled  # specific: list only
        widget.timepoints.mode.value = "random"
        widget.timepoints.n_random.value = 3
        assert widget.timepoints.listed.disabled
        widget.z_slices.listed.value = "2, 5-7"
        widget.three_d.value = True
        assert widget.patches_per_image.disabled
        widget.use_patches.value = True
        widget.patches_per_image.value = 4

        sampling = widget.get_config().sampling

        assert (sampling.timepoints.mode, sampling.timepoints.n) == ("random", 3)
        assert sampling.z_slices.mode == "specific"
        assert sampling.z_slices.values == [2, 5, 6, 7]
        assert sampling.z_slices.n is None
        assert sampling.volumetric
        assert sampling.patches is not None and sampling.patches.per_image == 4

        widget.z_slices.mode.value = "all"
        assert widget.get_config().sampling.z_slices.mode == "all"

    @pytest.mark.parametrize("text", ["", "a", "3-1", "-2"])
    def test_bad_plane_list_shows_an_inline_error(self, tmp_path, text):
        widget = WorkflowWidget(self._conn(), home=tmp_path)
        widget.timepoints.listed.value = text
        widget._resolve()
        assert "Timepoints" in widget.status.value
        assert "oai-error" in widget.status.value

    def test_containers_are_listed_and_a_change_resets_the_selection(self, tmp_path):
        conn = self._conn(
            [self._container(7, "plate A"), self._container(8, "plate B")]
        )
        with patch(
            "omero_annotate_ai.widgets.workflow_widget.get_container_info",
            return_value={
                "total_images": 4,
                "container_name": "plate A",
                "dimensions": {"C": 2},
                "channel_names": ["DAPI", "GFP"],
            },
        ):
            widget = WorkflowWidget(conn, home=tmp_path)
            widget.container.value = (7,)
            assert widget.container.options == (
                ("plate A (ID 7)", 7),
                ("plate B (ID 8)", 8),
            )
            assert "0: DAPI, 1: GFP" in widget.container_info.value
            assert widget.channel.options == (("0: DAPI", 0), ("1: GFP", 1))

            widget.summary.value = "old summary"
            widget.add["training"].value = 5
            widget.container.value = (8,)

        assert widget.summary.value == ""
        assert widget.add["training"].value == 0

    def test_open_lists_sets_shows_summary_and_requests_additions(self, tmp_path):
        local = tmp_path / "local" / "abc_local-set"
        local.mkdir(parents=True)
        (local / "config.yaml").write_text("name: x\n")
        info = Mock(table_id=99, created="")
        info.name = "plate_set"
        summary = TrainingSetSummary(
            name="plate_set",
            table_id=99,
            storage="omero",
            progress={"training": (2, 3), "validation": (0, 1), "test": (0, 0)},
            sessions=(
                SessionRecord(
                    id=1,
                    started="2026-11-07T10:00:00",
                    status="finished",
                    n_annotated=2,
                    note="nuclei only",
                ),
            ),
        )
        conn = self._conn([self._container(7, "plate A")])
        with (
            patch(
                "omero_annotate_ai.widgets.workflow_widget.get_container_info",
                return_value={},
            ),
            patch(
                "omero_annotate_ai.trainingset.list_training_sets",
                return_value=[info],
            ),
            patch(
                "omero_annotate_ai.widgets.workflow_widget.summarize",
                return_value=summary,
            ),
        ):
            widget = WorkflowWidget(conn, home=tmp_path)
            widget.container.value = (7,)
            widget.mode.value = "open"
            assert [value for _, value in widget.sets.options] == [99, local]
            widget.sets.value = 99
            widget.add["training"].value = 2

        assert "2 / 3 annotated" in widget.summary.value
        assert "nuclei only" in widget.summary.value
        assert "test" not in widget.summary.value  # empty splits are left out
        assert widget.request() == OpenTrainingSet(
            99, {"training": 2, "validation": 0, "test": 0}
        )

    def test_review_count_leaves_excluded_units_out(self, tmp_path):
        annotated = Row(image_name="a", annotation_id="a", processed=True)
        excluded = Row(image_name="b", annotation_id="b")
        excluded.mark_excluded(session=1)
        ts = Mock(table_id=5)
        ts.name = "set"
        ts.units.return_value = (annotated, excluded)
        widget = WorkflowWidget(self._conn(), home=tmp_path)
        with patch.object(widget, "training_set", return_value=ts):
            widget.mode.value = "open"
            widget.task.value = "review"
            widget._resolve()

        assert "1 annotated units to review" in widget.status.value

    def test_open_without_a_selection_shows_an_inline_error(self, tmp_path):
        widget = WorkflowWidget(self._conn(), home=tmp_path)
        widget.mode.value = "open"
        widget._resolve()
        assert "Select a training set" in widget.status.value

    def test_open_or_create_adds_to_the_current_counts(self, tmp_path):
        ts = Mock()
        ts.config.training.train_n, ts.config.training.validate_n = 3, 1
        ts.config.training.test_n = 0
        with patch.object(TrainingSet, "open", return_value=ts) as opened:
            result = open_or_create(
                OpenTrainingSet(5, {"training": 2, "validation": 0, "test": 1}),
                "conn",
                home=tmp_path,
            )
        assert result is ts
        assert opened.call_args.args == (5, "conn")
        ts.extend.assert_called_once_with(train_n=5, validate_n=1, test_n=1)

    def test_events_drive_progress_and_log(self, tmp_path):
        widget = WorkflowWidget(self._conn(), home=tmp_path)
        widget.events(SessionStarted(session=3, pending=4))
        widget.events(UnitCommitted(annotation_id="a", label_id=1, roi_id=2))
        widget.events(UploadFailed(annotation_id="b", error="timeout"))

        assert (widget.progress.value, widget.progress.max) == (1, 4)
        assert "Session 3: 4 units" in widget.log.value
        assert "Upload failed for b: timeout" in widget.log.value

    def test_note_needs_a_session(self, tmp_path):
        widget = WorkflowWidget(self._conn(), home=tmp_path)
        widget.note.value = "looks good"
        widget._save_note()
        assert "Pick a set with a session" in widget.status.value

    def test_note_after_changing_container_creates_nothing(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        conn = omero.conn()
        conn.getObjects.return_value = []
        widget = WorkflowWidget(conn, home=tmp_path / "home")
        widget.name.value = "widget_set"
        widget.counts["training"].value, widget.counts["validation"].value = 2, 0
        widget.training_set(
            image_source=source,
            omero_writes=omero,
            images=[source.get_image(i) for i in (1, 2)],
        )
        widget.annotate(ScriptedAnnotator(image_mask))

        widget._reset_selection()  # the user picks another container
        widget.note.value = "for the old set"
        widget._save_note()

        assert widget.note_session.options == ()
        assert "Pick a set with a session" in widget.status.value
        assert len(omero.tables) == 1  # no second set was created

    def test_new_set_annotate_and_note_on_the_real_core(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        conn = omero.conn()
        conn.getObjects.return_value = []
        widget = WorkflowWidget(conn, home=tmp_path / "home")
        widget.name.value = "widget_set"
        widget.counts["training"].value, widget.counts["validation"].value = 2, 0

        ts = widget.training_set(
            image_source=source,
            omero_writes=omero,
            images=[source.get_image(i) for i in (1, 2)],
        )
        saved = widget.annotate(ScriptedAnnotator(image_mask), note="first pass")
        assert widget.note.value == "first pass"  # prefilled to edit
        assert widget.note_session.value == ts.config.sessions[-1].id
        widget.note.value = "second look: fine"
        widget._save_note()

        assert saved == 2
        sessions = ts.config.sessions
        assert [s.note for s in sessions] == ["second look: fine"]  # replaced
        assert widget.progress.value == 2
        assert widget.training_set() is ts  # resolved once
        assert "second look: fine" in omero.config_text[ts.table_id]

    def test_review_annotated_runs_a_review_session(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        conn = omero.conn()
        conn.getObjects.return_value = []
        widget = WorkflowWidget(conn, home=tmp_path / "home")
        widget.name.value = "widget_set"
        widget.counts["training"].value, widget.counts["validation"].value = 2, 0
        ts = widget.training_set(
            image_source=source,
            omero_writes=omero,
            images=[source.get_image(i) for i in (1, 2)],
        )
        widget.annotate(ScriptedAnnotator(image_mask))

        widget.mode.value = "open"
        widget._training_set = ts  # as if the set was opened from the list
        widget.task.value = "review"

        def edit(pixels, mask):
            out = mask.copy()
            out[0, 0] = 0
            return out

        revised = widget.annotate(ScriptedAnnotator(image_mask, review_fn=edit))

        assert revised == 2
        assert ts.config.sessions[-1].kind == "review"
        assert "review, finished, 2 revised" in render_summary(summarize(ts.bundle_dir))


@pytest.mark.skipif(not WIDGETS_AVAILABLE, reason="Widget dependencies not available")
@pytest.mark.unit
class TestContainerPicker:
    """Group/owner narrowing, search that keeps the picks, go to an ID."""

    @staticmethod
    def _conn(containers):
        conn = TestWorkflowWidget._conn(
            [TestWorkflowWidget._container(cid, name) for cid, name in containers]
        )
        bob = Mock()
        bob.getFullName.return_value = "Bob B"
        bob.getId.return_value = 2
        me = Mock()
        me.getFullName.return_value = "Me Myself"
        me.getId.return_value = 1
        conn.getObject.return_value.groupSummary.return_value = ([bob], [me])
        return conn

    def test_lists_my_containers_by_default_and_all_on_request(self):
        from omero_annotate_ai.widgets.container_picker import ContainerPicker

        conn = self._conn([(7, "alpha")])
        picker = ContainerPicker(conn)
        assert picker.group.options == (("lab", 3),)
        assert picker.owner.options == (
            ("Me", 1),
            ("All members", -1),
            ("Bob B", 2),
        )
        assert conn.getObjects.call_args.kwargs == {"opts": {"owner": 1}}
        picker.owner.value = -1
        assert conn.getObjects.call_args.kwargs == {"opts": None}
        assert picker.container.options == (("alpha (ID 7)", 7),)

    def test_search_filters_the_list_but_keeps_the_picks(self):
        from omero_annotate_ai.widgets.container_picker import ContainerPicker

        changes = []
        picker = ContainerPicker(
            self._conn([(7, "alpha"), (8, "beta"), (9, "gamma")]),
            multiple=True,
            on_change=lambda: changes.append(1),
        )
        picker.container.value = (7,)
        picker.search.value = "gam"
        assert [cid for _, cid in picker.container.options] == [7, 9]
        assert picker.container.value == (7,)
        assert "1 of 3" in picker.count.value
        picker.container.value = (7, 9)
        assert picker.selected == [7, 9]
        assert "alpha (ID 7), gamma (ID 9)" in picker.picked_info.value
        picker.search.value = "8"  # an ID matches too
        assert [cid for _, cid in picker.container.options] == [7, 9, 8]
        assert len(changes) == 2  # filtering is not a change of picks

    def test_go_to_id_switches_to_the_containers_group(self):
        from omero_annotate_ai.widgets.container_picker import ContainerPicker

        conn = self._conn([(42, "elsewhere")])
        other = Mock()
        other.getName.return_value = "other lab"
        other.getId.return_value = 5
        conn.getGroupsMemberOf.return_value.append(other)
        picker = ContainerPicker(conn)
        assert picker.find.disabled
        picker.search.value = "42"
        assert not picker.find.disabled
        picker.search.value = "\N{SUPERSCRIPT TWO}"  # a digit to Python, not an ID
        assert picker.find.disabled
        picker.search.value = "42"
        with patch(
            "omero_annotate_ai.widgets.container_picker.find_container",
            return_value=5,
        ):
            picker.find.click()
        conn.setGroupForSession.assert_called_with(5)
        assert picker.group.value == 5
        assert picker.owner.value == -1
        assert picker.selected == [42]
        assert picker.search.value == ""

    def test_go_to_an_unknown_id_is_reported(self):
        from omero_annotate_ai.widgets.container_picker import ContainerPicker

        errors = []
        picker = ContainerPicker(self._conn([]), on_error=errors.append)
        picker.search.value = "99"
        with patch(
            "omero_annotate_ai.widgets.container_picker.find_container",
            return_value=None,
        ):
            picker.find.click()
        assert errors == ["No dataset with ID 99 that you can read"]

    def test_server_without_groups_still_lists_containers(self):
        from omero_annotate_ai.widgets.container_picker import ContainerPicker

        conn = self._conn([(7, "alpha")])
        conn.getGroupsMemberOf.side_effect = RuntimeError("no admin service")
        errors = []
        picker = ContainerPicker(conn, on_error=errors.append)
        assert picker.group.layout.display == "none"
        assert picker.container.options == (("alpha (ID 7)", 7),)
        assert "Could not list groups" in errors[0]


@pytest.mark.skipif(not WIDGETS_AVAILABLE, reason="Widget dependencies not available")
@pytest.mark.unit
class TestChannelsAndWells:
    """Channel table and well filter, and what they write into the config."""

    def test_training_channels_follow_the_annotated_channel(self):
        from omero_annotate_ai.forms import input_channels
        from omero_annotate_ai.widgets.channels import ChannelTable

        table = ChannelTable()
        table.set_channels(["DAPI", "GFP", "Actin"])
        assert input_channels(table.rows_data(), 0) is None  # just the annotated one
        table.label.value = 1
        assert [r.train.value for r in table.rows] == [False, True, False]
        assert table.rows[1].show.disabled
        table.rows[0].train.value = True
        assert input_channels(table.rows_data(), 1) == [0, 1]
        table.rows[0].train.value = table.rows[1].train.value = False
        with pytest.raises(ValueError, match="at least one channel"):
            input_channels(table.rows_data(), 1)

    def test_context_channels_and_normalisation(self):
        from omero_annotate_ai.forms import display_config
        from omero_annotate_ai.widgets.channels import ChannelTable

        table = ChannelTable()
        table.set_channels(["DAPI", "GFP", "Actin"])
        assert not table.rows[0].colormap.disabled  # the annotated channel's colour
        assert table.rows[0].colormap.value == "gray"
        assert table.rows[1].colormap.disabled  # not shown
        table.rows[2].show.value = True
        table.rows[2].colormap.value = "red"
        assert display_config(table.rows_data(), 0).specs() == [(2, "Actin", "red")]
        table.method.value = "none"
        assert table.low.disabled
        table.apply_at_export.value = True
        normalization = table.normalization()
        assert normalization.method == "none" and normalization.apply_at_export

    @staticmethod
    def _wells():
        wells = {
            i: {
                "CellLine": "HeLa" if i % 2 else "U2OS",
                "Treatment": "DMSO" if i < 10 else "Drug",
                "WellName": f"W{i}",
            }
            for i in range(16)
        }
        return wells, {"Treatment", "CellLine"}

    def test_well_filter_offers_mihcsme_keys_and_counts_matches(self):
        from omero_annotate_ai.widgets.well_filter import WellFilter

        well_filter = WellFilter()
        with patch(
            "omero_annotate_ai.widgets.well_filter.plate_well_metadata",
            return_value=self._wells(),
        ):
            well_filter.load(Mock(), "plate", [5])
        assert "All 16 wells" in well_filter.summary.value
        well_filter.add.click()
        condition = well_filter.conditions[0]
        # MIHCSME keys first; a key naming every well is no condition.
        assert condition.key.options == (
            ("CellLine (MIHCSME)", "CellLine"),
            ("Treatment (MIHCSME)", "Treatment"),
        )
        assert condition.accepted.options == (
            ("HeLa (8 wells)", "HeLa"),
            ("U2OS (8 wells)", "U2OS"),
        )
        condition.accepted.value = ("HeLa",)
        well_filter.add.click()
        second = well_filter.conditions[1]
        second.key.value = "Treatment"
        second.accepted.value = ("Drug",)
        assert well_filter.filters() == {"CellLine": ["HeLa"], "Treatment": ["Drug"]}
        assert "3 of 16 wells kept" in well_filter.summary.value
        well_filter.mode.value = "exclude"
        assert "13 of 16 wells kept" in well_filter.summary.value
        second.remove.click()
        assert well_filter.filters() == {"CellLine": ["HeLa"]}

    def test_datasets_have_no_well_filter(self):
        from omero_annotate_ai.widgets.well_filter import WellFilter

        well_filter = WellFilter()
        well_filter.load(Mock(), "dataset", [5])
        assert well_filter.add.disabled
        assert well_filter.filters() is None

    def test_form_writes_containers_channels_and_wells_to_the_config(self, tmp_path):
        conn = TestWorkflowWidget._conn(
            [
                TestWorkflowWidget._container(7, "plate A"),
                TestWorkflowWidget._container(8, "plate B"),
            ]
        )
        module = "omero_annotate_ai.widgets"
        with (
            patch(
                f"{module}.workflow_widget.get_container_info",
                return_value={"channel_names": ["DAPI", "GFP"]},
            ),
            patch(
                f"{module}.well_filter.plate_well_metadata",
                return_value=self._wells(),
            ),
        ):
            widget = WorkflowWidget(conn, home=tmp_path)
            widget.container_type.value = "plate"
            widget.container.value = (7, 8)
        assert "2 containers" in widget.container_info.value
        widget.channels.rows[1].show.value = True
        widget.wells.add.click()
        widget.wells.conditions[0].accepted.value = ("U2OS",)
        widget.wells.mode.value = "exclude"

        config = widget.get_config()

        assert config.omero.container_type == "plate"
        assert config.omero.container_ids == [7, 8]
        assert config.omero.well_filters == {"CellLine": ["U2OS"]}
        assert config.omero.well_filter_mode == "exclude"
        assert config.display.specs() == [(1, "GFP", "magenta")]
        assert config.sampling.input_channels is None


@pytest.mark.unit
class TestWidgetFallbacks:
    """Test widget behavior when dependencies are missing."""

    def test_widget_import_fallback(self):
        """
        Tests that the widget imports fail gracefully when dependencies are missing.
        This test ensures that an `ImportError` is raised when the `ipywidgets`
        package is not available.
        """
        # Clear the module from sys.modules if it's already imported
        widget_module = "omero_annotate_ai.widgets.omero_connection_widget"
        if widget_module in sys.modules:
            del sys.modules[widget_module]

        with (
            patch.dict("sys.modules", {"ipywidgets": None}),
            pytest.raises(ImportError),
        ):
            importlib.import_module(widget_module)

    def test_widget_creation_without_ipywidgets(self):
        """
        Tests the widget creation behavior without `ipywidgets`.
        This test verifies that the module structure handles the case where `ipywidgets`
        is not available.
        """
        # This test verifies that the module structure handles missing dependencies
        if importlib.util.find_spec("ipywidgets") is not None:
            pytest.skip("ipywidgets is available, cannot test fallback")


@pytest.mark.unit
@pytest.mark.skipif(not WIDGETS_AVAILABLE, reason="Widget dependencies not available")
class TestTrainingDataWidget:
    """Pick a set (OMERO or local), see its progress, export it."""

    @staticmethod
    def _local_set(tmp_path):
        from tests.fakes import annotate, create_set

        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        assert annotate(ts) == 2
        return ts

    def test_local_set_is_listed_summarized_and_exported(self, tmp_path):
        from omero_annotate_ai.widgets.training_data_widget import TrainingDataWidget

        ts = self._local_set(tmp_path)
        widget = TrainingDataWidget(None, home=tmp_path / "home")
        assert [value for _, value in widget.sets.options] == [ts.bundle_dir]

        widget.sets.value = ts.bundle_dir
        assert "2 / 2 annotated" in widget.summary.value
        assert widget.training_channels.disabled  # a local set keeps its channels
        assert widget.get_selected_table_id() is None
        assert widget.selected_config().name == ts.name
        out = tmp_path / "out"
        widget.output_dir.value = str(out)
        widget.export_button.click()

        assert "Exported to" in widget.status.value, widget.status.value
        assert len(list((out / "train_input").glob("*.tif"))) == 2
        assert (out / "normalization.json").exists()

    def test_omero_set_exports_with_the_form_options(self, tmp_path):
        from omero_annotate_ai.trainingset import TrainingSetInfo
        from omero_annotate_ai.widgets.training_data_widget import TrainingDataWidget

        config, _, _ = omero_set(tmp_path)
        config.sampling.label_channel = 1
        summary = TrainingSetSummary(
            name="nuclei", table_id=42, storage="omero", progress={}, sessions=()
        )
        conn = TestWorkflowWidget._conn([TestWorkflowWidget._container(7, "ds")])
        module = "omero_annotate_ai.widgets.training_data_widget"
        with (
            patch(
                "omero_annotate_ai.trainingset.list_training_sets",
                return_value=[TrainingSetInfo(42, "nuclei", "")],
            ),
            patch(f"{module}.summarize", return_value=summary),
            patch(f"{module}.read_set_config", return_value=config),
            patch(f"{module}.export_training_set") as export,
        ):
            export.return_value = {"base_dir": tmp_path, "stats": {"n_x": 1}}
            widget = TrainingDataWidget(conn, home=tmp_path)
            widget.container.value = 7
            widget.sets.value = 42
            assert widget.label_channel.value == 1
            assert widget.training_channels.value == "1"
            assert widget.output_dir.value.endswith("fake_set_42")
            widget.training_channels.value = "2"
            widget.normalization.value = True
            widget.export_button.click()

        assert export.call_args.args[0] == 42
        assert export.call_args.kwargs == {
            "training_channels": [2],
            "label_channel": 1,
            "apply_normalization": True,
            "home": tmp_path,
        }
        assert "Exported to" in widget.status.value

    def test_missing_output_folder_is_an_inline_error(self, tmp_path):
        from omero_annotate_ai.widgets.training_data_widget import TrainingDataWidget

        ts = self._local_set(tmp_path)
        widget = TrainingDataWidget(None, home=tmp_path / "home")
        widget.sets.value = ts.bundle_dir
        widget.output_dir.value = ""
        widget.export_button.click()
        assert "Choose an output folder" in widget.status.value
        assert widget.result is None

    def _omero_widget(self, tmp_path, config, summary=None):
        """A widget with OMERO set 42 picked (listing, summary and config patched)."""
        from omero_annotate_ai.trainingset import TrainingSetInfo
        from omero_annotate_ai.widgets.training_data_widget import TrainingDataWidget

        summary = summary or TrainingSetSummary(
            name="nuclei", table_id=42, storage="omero", progress={}, sessions=()
        )
        conn = TestWorkflowWidget._conn([TestWorkflowWidget._container(7, "ds")])
        module = "omero_annotate_ai.widgets.training_data_widget"
        with (
            patch(
                "omero_annotate_ai.trainingset.list_training_sets",
                return_value=[TrainingSetInfo(42, "nuclei", "")],
            ),
            patch(f"{module}.summarize", return_value=summary),
            patch(f"{module}.read_set_config", return_value=config),
        ):
            widget = TrainingDataWidget(conn, home=tmp_path)
            widget.container.value = 7
            widget.sets.value = 42
        return widget

    def test_more_than_one_training_channel_is_refused_inline(self, tmp_path):
        config, _, _ = omero_set(tmp_path)
        widget = self._omero_widget(tmp_path, config)
        widget.training_channels.value = "0, 1"
        with patch(
            "omero_annotate_ai.trainingset.read_set_config", return_value=config
        ):
            widget.export_button.click()
        assert "trains on one channel" in widget.status.value
        assert widget.result is None

    def test_unexpected_errors_never_leave_the_widget_stuck(self, tmp_path):
        config, _, _ = omero_set(tmp_path)
        widget = self._omero_widget(tmp_path, config)
        with patch(
            "omero_annotate_ai.widgets.training_data_widget.export_training_set",
            side_effect=RuntimeError("connection lost"),
        ):
            widget.export_button.click()
        assert "Export failed: connection lost" in widget.status.value
        assert not widget.export_button.disabled

        with patch(
            "omero_annotate_ai.widgets.training_data_widget.summarize",
            side_effect=RuntimeError("session expired"),
        ):
            widget.sets.value = None
            widget.sets.value = 42
        assert "session expired" in widget.status.value
        assert widget.selected_config() is None

    def test_train_uses_the_export_and_the_form(self, tmp_path):
        config, _, _ = omero_set(tmp_path)
        widget = self._omero_widget(tmp_path, config)
        assert widget.model_name.value == config.name
        assert widget.epochs.value == 50  # micro-SAM's own default
        widget.trainer.value = "cellpose"
        assert widget.epochs.value == 100
        with pytest.raises(ValueError, match="Export the training set first"):
            widget.train()

        widget.result = {"base_dir": str(tmp_path / "export")}
        widget.epochs.value = 3
        with patch("omero_annotate_ai.widgets.training_data_widget.train") as train:
            assert widget.train(batch_size=4) is train.return_value
        assert train.call_args.args == (
            tmp_path / "export",
            "cellpose",
            tmp_path / "export" / "model",
        )
        assert train.call_args.kwargs == {
            "model_name": config.name,
            "epochs": 3,
            "batch_size": 4,
        }


@pytest.mark.unit
class TestLazyWidgetImport:
    """The package root imports without the notebooks extra."""

    def test_root_imports_without_ipywidgets(self):
        code = (
            "import sys; sys.modules['ipywidgets'] = None; sys.modules['IPython'] = None; "
            "import omero_annotate_ai; print('ok')"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, out.stderr
        assert "ok" in out.stdout

    def test_widget_factories_still_exported(self):
        import omero_annotate_ai as pkg

        assert callable(pkg.create_workflow_widget)
        assert "create_workflow_widget" in pkg.__all__
