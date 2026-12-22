# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*For publication*: what a set needs before others can find, use and cite it.

Nothing here is needed to outline. The exports (RO-Crate, Croissant, bioimage.io) take
it from the set's description, and what nobody filled in stays empty: no licence is
chosen for people, and annotators are numbered unless they enter their own name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from bioimage_annotation_schema import datamodel as bas
from pydantic import ValidationError
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..sharing import public_names

if TYPE_CHECKING:
    from .window import MainWindow

LICENCES = (
    (None, "Not chosen yet"),
    ("CC-BY-4.0", "CC-BY-4.0: anybody may use it, and names you"),
    ("CC0-1.0", "CC0-1.0: anybody may use it, without conditions"),
)
_ORCID = "https://orcid.org/"


class PersonFields(QWidget):
    """One person: first name, last name and ORCID. All empty: nobody."""

    def __init__(self, person: bas.Person | None, who: str) -> None:
        super().__init__()
        self.person = person
        self.first, self.last, self.orcid = QLineEdit(), QLineEdit(), QLineEdit()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for name, field, width in (
            ("First name", self.first, 2),
            ("Last name", self.last, 3),
            ("ORCID, if any", self.orcid, 3),
        ):
            field.setPlaceholderText(name)
            field.setAccessibleName(f"{who}: {name}")
            layout.addWidget(field, width)
        if person is not None:
            self.first.setText(person.first_name)
            self.last.setText(person.last_name)
            self.orcid.setText((person.orcid or "").removeprefix(_ORCID))

    def value(self) -> bas.Person | None:
        """
        Raises:
            ValueError: A name is missing or the ORCID is not one (in plain words).
        """
        first, last = self.first.text().strip(), self.last.text().strip()
        orcid = self.orcid.text().strip().rstrip("/").rsplit("/", 1)[-1].upper()
        if not (first or last or orcid):
            return None
        if not (first and last):
            raise ValueError("Give a first and a last name for every person.")
        kept = self.person.model_dump(exclude_none=True) if self.person else {}
        kept |= {"first_name": first, "last_name": last}
        kept["orcid"] = f"{_ORCID}{orcid}" if orcid else None
        try:
            return bas.Person.model_validate(kept)
        except ValidationError:
            raise ValueError(
                f"The ORCID of {first} {last} should look like 0000-0001-2345-6789."
            ) from None


class PublishDialog(QDialog):
    def __init__(self, window: MainWindow, ts: Any) -> None:
        super().__init__(window)
        self.window_, self.ts = window, ts
        self._closed = False
        config = ts.config
        self.setWindowTitle(f"For publication: {ts.name}")
        self.setModal(True)
        self.setMinimumWidth(640)

        intro = QLabel(
            "What others need to use and cite this set. It goes into the copies made "
            "for them (RO-Crate, Croissant, bioimage.io) and can wait until then."
        )
        intro.setProperty("role", "muted")
        intro.setWordWrap(True)
        self.title = QLineEdit(config.study.title if config.study else "")
        self.title.setPlaceholderText(ts.name)
        self.description = _text(config.description, "What the images show, and why")
        self.criteria = _text(
            config.methodology.criteria, "The rule everybody outlines by"
        )
        people = QWidget()
        self.people = QVBoxLayout(people)
        self.people.setContentsMargins(0, 0, 0, 0)
        self.people.setSpacing(6)
        self.authors: list[PersonFields] = []
        for person in config.authors or [None]:
            self.add_author(person)
        more = QPushButton("Add an author")
        more.setProperty("role", "link")
        more.setAutoDefault(False)
        more.clicked.connect(self.one_more_author)
        self.people.addWidget(more, 0, Qt.AlignmentFlag.AlignLeft)

        self.licence = QComboBox()
        for value, text in LICENCES:
            self.licence.addItem(text, value)
        self.licence.setCurrentIndex(self.licence.findData(config.license))

        self.me = PersonFields(ts.my_name, "You")
        number = public_names(config.model_copy(update={"extensions": {}})).get(
            ts.user or "", "a number"
        )
        named = QLabel(
            f"These copies call you {number}, not by your login name. Enter your name here "
            "only if you want to be named."
        )
        named.setProperty("role", "muted")
        named.setWordWrap(True)
        self.notes = QCheckBox("Include the notes people left for each other")
        publish = config.own_extension().get("publish", {})
        self.notes.setChecked(bool(publish.get("notes")))

        self.fields = QWidget()
        form = QFormLayout(self.fields)
        form.setContentsMargins(0, 0, 12, 0)
        form.setVerticalSpacing(12)
        form.setHorizontalSpacing(16)
        form.addRow("Title", self.title)
        form.addRow("Description", self.description)
        form.addRow("What counts as an object", self.criteria)
        form.addRow("Authors", people)
        form.addRow("Licence", self.licence)
        you = QVBoxLayout()
        you.setSpacing(6)
        you.addWidget(self.me)
        you.addWidget(named)
        form.addRow("You as annotator", you)
        form.addRow("", self.notes)

        self.scroll = QScrollArea()  # a paper can have many authors
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setWidget(self.fields)
        self.error = QLabel()
        self.error.setProperty("role", "error")
        self.error.setWordWrap(True)
        self.error.hide()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.button = QPushButton("Save")
        self.button.setProperty("primary", "true")
        self.button.setDefault(True)
        self.button.clicked.connect(self.save)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        layout.addWidget(intro)
        layout.addWidget(self.scroll, 1)
        layout.addSpacing(8)
        layout.addWidget(self.error)
        layout.addLayout(buttons)
        self.fit()

    def fit(self) -> None:
        """As tall as the fields need, within the window behind it."""
        width = self.minimumWidth() - 48  # without the margins of the dialog
        needed = self.fields.heightForWidth(width) + 4
        self.scroll.setMinimumHeight(min(needed, max(self.window_.height() - 240, 300)))
        self.adjustSize()

    def one_more_author(self) -> None:
        fields = self.add_author(None)
        self.fit()
        fields.first.setFocus()
        self.scroll.ensureWidgetVisible(fields)

    def add_author(self, person: bas.Person | None) -> PersonFields:
        fields = PersonFields(person, f"Author {len(self.authors) + 1}")
        self.people.insertWidget(len(self.authors), fields)
        self.authors.append(fields)
        return fields

    def values(self) -> dict[str, Any]:
        """The fields for :meth:`TrainingSet.describe`.

        Raises:
            ValueError: A person is not complete.
        """
        config = self.ts.config
        title = self.title.text().strip()
        study = config.study.model_dump(exclude_none=True) if config.study else {}
        if title:
            study["title"] = title
        criteria = self.criteria.toPlainText().strip() or None
        return {
            # A study without a title is not one the schema knows
            "study": study if title or config.study else None,
            "description": self.description.toPlainText().strip() or None,
            "methodology": config.methodology.model_copy(update={"criteria": criteria}),
            "authors": [p for f in self.authors if (p := f.value()) is not None],
            "license": self.licence.currentData(),
        }

    def save(self) -> None:
        try:
            values, me = self.values(), self.me.value()
        except ValueError as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        ts, notes = self.ts, self.notes.isChecked()
        self.button.setEnabled(False)

        def write() -> None:
            ts.describe(**values)
            if me != ts.my_name:
                ts.name_me(me)
            if notes != bool(ts.config.own_extension().get("publish", {}).get("notes")):
                ts.share_notes(notes)

        def done(_: None) -> None:
            if not self._closed:
                self.accept()

        def failed(_: BaseException) -> None:
            if not self._closed:
                self.button.setEnabled(True)
                self.error.setText("This was not saved. Try again.")
                self.error.show()

        self.window_.run_io(write, done, "save this", failed)

    def done(self, result: int) -> None:
        self._closed = True
        super().done(result)


def _text(text: str | None, hint: str) -> QPlainTextEdit:
    field = QPlainTextEdit(text or "")
    field.setPlaceholderText(hint)
    field.setTabChangesFocus(True)
    field.setFixedHeight(76)
    return field
