"""Interactive widget for OMERO server connections.

The password is never stored. A password login can save a token instead ("Stay
logged in"), so the next connection to that server needs no password; tokens for
several servers can be kept side by side.
"""

from typing import Any

import ipywidgets as widgets
from IPython.display import clear_output, display

from ..errors import ConnectionFailed
from ..omero.simple_connection import (
    KnownServer,
    SimpleOMEROConnection,
    is_url_host,
)
from ..omero.tokens import DEFAULT_IDLE_DAYS, login_for


class OMEROConnectionWidget:
    """Interactive widget for creating OMERO connections; never stores passwords."""

    DEFAULT_PORT = 4064

    def __init__(self):
        """Initialize the OMERO connection widget."""
        self.connection_manager = SimpleOMEROConnection()
        self.connection = None
        self._suppress_dropdown_events = False
        self._create_widgets()
        self._setup_observers()
        self._load_existing_config()

    def _create_widgets(self):
        """Create all widget components."""

        # Header
        self.header = widgets.HTML(
            value="<h3>🔌 OMERO Server Connection</h3>",
            layout=widgets.Layout(margin="0 0 20px 0"),
        )

        # Servers logged in to before; one with a saved login needs no password
        self.server_dropdown = widgets.Dropdown(
            options=[("New server", None)],
            value=None,
            description="Server:",
            style={"description_width": "initial"},
            layout=widgets.Layout(width="auto", min_width="400px"),
        )
        self.forget_button = widgets.Button(
            description="Forget",
            icon="trash",
            disabled=True,
            tooltip=(
                "Remove this server from the list and end its saved login "
                "(also on the server)"
            ),
        )
        self.remember_widget = widgets.Checkbox(
            value=True,
            description=(
                "Stay logged in on this computer (saves a token; it ends after "
                f"{DEFAULT_IDLE_DAYS} days unused)"
            ),
            indent=False,
            layout=widgets.Layout(width="auto"),
        )

        # Connection fields
        self.host_widget = widgets.Text(
            description="Host:",
            placeholder="omero.server.edu or wss://server/omero-ws",
            style={"description_width": "initial"},
        )

        self.port_widget = widgets.BoundedIntText(
            value=self.DEFAULT_PORT,
            min=1,
            max=65535,
            description="Port:",
            style={"description_width": "initial"},
        )

        self.username_widget = widgets.Text(
            description="Username:",
            placeholder="your_username",
            style={"description_width": "initial"},
        )

        self.password_widget = widgets.Password(
            description="Password:",
            placeholder="Enter password",
            style={"description_width": "initial"},
        )

        self.session_key_widget = widgets.Password(
            description="Session key:",
            placeholder="instead of username and password (e.g. from OMERO.web)",
            style={"description_width": "initial"},
        )

        self.group_widget = widgets.Text(
            description="Group:",
            placeholder="Optional group name",
            style={"description_width": "initial"},
        )

        self.secure_widget = widgets.Checkbox(
            value=True,
            description="Encrypt data transfer",
            style={"description_width": "initial"},
            tooltip=(
                "Login is always encrypted. Untick to move image data over plain "
                "TCP after login (faster on a trusted network). Always on for "
                "ws:// and wss:// hosts."
            ),
        )

        # Action buttons
        self.connect_button = widgets.Button(
            description="Connect", button_style="success", icon="check"
        )

        # Status display
        self.status_output = widgets.Output()

        # Config info display
        self.config_info = widgets.HTML(
            value="", layout=widgets.Layout(margin="10px 0")
        )

        # Group widgets
        connection_fields = widgets.VBox(
            [
                self.host_widget,
                self.port_widget,
                self.username_widget,
                self.password_widget,
                self.session_key_widget,
                self.group_widget,
                self.secure_widget,
                self.remember_widget,
            ]
        )

        self.main_widget = widgets.VBox(
            [
                self.header,
                widgets.HBox([self.server_dropdown, self.forget_button]),
                self.config_info,
                connection_fields,
                self.connect_button,
                self.status_output,
            ]
        )

    def _setup_observers(self):
        """Setup widget observers."""
        self.server_dropdown.observe(self._on_server_selected, names="value")
        # Websocket URL hosts carry their own port and must stay encrypted
        self.host_widget.observe(self._on_host_changed, names="value")
        self.connect_button.on_click(self._connect)
        self.forget_button.on_click(lambda _: self._forget_server())

    def _on_host_changed(self, change):
        """Disable Port and force encryption for ws:// and wss:// hosts."""
        url_host = is_url_host(change["new"])
        self.port_widget.disabled = url_host
        if url_host:
            self.secure_widget.value = True
        self.secure_widget.disabled = url_host

    def _load_existing_config(self):
        """Load existing configuration and pre-populate the connection fields."""
        config = self.connection_manager.load_config_files() or {}

        if not config:
            self._populate_servers()
            return

        # `config.get(key, "")` is not enough here: a key can be present with a
        # None value when only some of the fields are set in .env.
        self.host_widget.value = (config.get("host") or "").strip()
        self.username_widget.value = (config.get("username") or "").strip()
        self.group_widget.value = (config.get("group") or "").strip()

        port = self._parse_port(config.get("port"))
        if port is not None:
            self.port_widget.value = port

        # Passwords are never stored, so there is none to fill in here.
        source = config.get("source", "configuration files")
        if source != "connection history":  # the Server list already shows that
            self.config_info.value = f"<i>Pre-filled from {source}</i>"

        self._populate_servers()

    def _parse_port(self, value: Any) -> int | None:
        """Coerce a port from a config file into a value the widget accepts."""
        try:
            port = int(value)
        except (TypeError, ValueError):
            return None
        return port if 1 <= port <= 65535 else None

    def _populate_servers(self) -> None:
        """List the known servers and select the one in the form, if listed."""
        servers = self.connection_manager.known_servers()
        current = (self.host_widget.value.strip(), self.username_widget.value.strip())
        selected = next(
            (x for x in servers if (x.host, x.username) == current),
            servers[0] if servers and not current[0] else None,
        )
        # Refreshing the list is not a user action, so it must not run the
        # selection handler - that would overwrite what the user typed.
        self._suppress_dropdown_events = True
        try:
            self.server_dropdown.options = [("New server", None)] + [
                (x.label, x) for x in servers
            ]
            self.server_dropdown.value = selected
        finally:
            self._suppress_dropdown_events = False
        if selected is not None:
            self._fill_from(selected)
        else:
            self._show_server(None)

    def _on_server_selected(self, change):
        if self._suppress_dropdown_events:
            return
        server = change["new"]
        if server is None:
            self._show_server(None)
            return
        self._fill_from(server)
        # Never carry a typed password over to another server
        self.password_widget.value = ""
        self.session_key_widget.value = ""

    def _fill_from(self, server: KnownServer) -> None:
        self.host_widget.value = server.host
        self.username_widget.value = server.username
        self.group_widget.value = server.group or ""
        port = self._parse_port(server.port)
        self.port_widget.value = port if port is not None else self.DEFAULT_PORT
        self._show_server(server)

    def _show_server(self, server: KnownServer | None) -> None:
        """Say whether the password is needed; Forget only for a listed server."""
        self.forget_button.disabled = server is None
        self.password_widget.placeholder = (
            "not needed: saved login"
            if server is not None and server.login is not None
            else "Enter password"
        )

    def _forget_server(self) -> None:
        server = self.server_dropdown.value
        if server is None:
            return
        with self.status_output:
            clear_output()
            self.connection_manager.forget_server(server)
            self.host_widget.value = ""
            self.username_widget.value = ""
            self.group_widget.value = ""
            self.port_widget.value = self.DEFAULT_PORT
            self._populate_servers()
            print(f"🗑️ Forgot {server.label}")

    def _connect(self, button):
        """Create the connection and save its details (never the password)."""
        with self.status_output:
            clear_output()
            try:
                config = self._get_widget_config()
                login = None
                if config["host"] and not (config["password"] or config["session_key"]):
                    login = login_for(
                        config["host"], config["username"], config["port"]
                    )
                if login is None and not self._validate_config(config):
                    return

                # Don't leak the previous gateway and its keep-alive thread
                self._close_existing_connection()

                print("🔌 Creating connection...")
                try:
                    self.connection = (
                        self.connection_manager.connect_saved(login)
                        if login is not None
                        else self.connection_manager.create_connection_from_config(
                            config
                        )
                    )
                except ConnectionFailed as error:
                    self.connection = None
                    print(f"❌ {error}")
                    return
                if not self.connection:  # a stand-in manager may return None
                    print("❌ Failed to create connection")
                    return

                print("✅ Connection created and ready to use!")
                self._print_connection_details()
                if login is not None:
                    print("🔑 Logged in with the saved login (no password needed)")
                elif not config["session_key"]:
                    self._populate_servers()
                    if not config["remember"]:
                        print("💾 Server saved for next time; the password is not")
                    elif getattr(self.connection_manager, "saved_login", None):
                        print(
                            "🔑 Login saved: next time pick this server and click "
                            "Connect, no password needed"
                        )
                    else:
                        print("⚠️ Connected, but the login could not be saved")

            except Exception as e:  # noqa: BLE001 - UI boundary: show any error in the widget
                print(f"❌ Error creating connection: {e}")
            finally:
                # Never leave a typed password sitting in the widget model
                self.password_widget.value = ""
                self.session_key_widget.value = ""

    def _close_existing_connection(self):
        """Close a connection this widget opened earlier, if any."""
        if self.connection is None:
            return

        try:
            self.connection.close()
        except Exception as e:  # noqa: BLE001 - UI boundary: show any error in the widget
            print(f"⚠️ Could not close previous connection: {e}")
        finally:
            self.connection = None

    def _print_connection_details(self):
        """Show who we connected as, without failing an otherwise good connection."""
        if self.connection is None:
            return
        try:
            print(f"👤 User: {self.connection.getUser().getName()}")
            print(f"🏢 Group: {self.connection.getGroupFromContext().getName()}")
        except Exception as e:  # noqa: BLE001 - UI boundary: show any error in the widget
            print(f"⚠️ Connected, but could not read user/group details: {e}")

    def _get_widget_config(self) -> dict[str, Any]:
        """Get configuration from widget values, including the plaintext password."""
        host = self.host_widget.value.strip()
        url_host = is_url_host(host)
        return {
            "host": host,
            "username": self.username_widget.value.strip(),
            # Not stripped: whitespace can be a legitimate part of a password.
            "password": self.password_widget.value,
            "session_key": self.session_key_widget.value.strip(),
            "group": self.group_widget.value.strip(),
            # URL hosts carry their own port; 4064 would override it.
            "port": None if url_host else self.port_widget.value,
            "secure": True if url_host else self.secure_widget.value,
            "remember": self.remember_widget.value,
        }

    def _validate_config(self, config: dict[str, Any]) -> bool:
        """Validate configuration."""
        if not config["host"]:
            print("❌ Host is required")
            return False
        if config["session_key"]:
            if config["group"]:
                print(
                    "ℹ️ Group is not used with a session key: the session keeps its own"
                )
            return True
        if not config["username"]:
            print("❌ Username is required")
            return False
        if not config["password"]:
            print("❌ Password is required")
            return False
        return True

    def display(self):
        """Display the widget."""
        display(self.main_widget)

    def get_connection(self):
        """Get the current OMERO connection.

        Returns:
            BlitzGateway connection object or None
        """
        return self.connection

    def get_config(self, include_password: bool = False) -> dict[str, Any]:
        """Get the current widget configuration.

        The password is left out by default: printing the returned dictionary in
        a notebook would otherwise write it into the saved .ipynb.

        Args:
            include_password: Include the plaintext password in the result

        Returns:
            Configuration dictionary
        """
        config = self._get_widget_config()
        if not include_password:
            config.pop("password", None)
            config.pop("session_key", None)
        return config


def create_omero_connection_widget() -> OMEROConnectionWidget:
    """Create an OMERO connection widget.

    Returns:
        OMEROConnectionWidget instance
    """
    return OMEROConnectionWidget()
