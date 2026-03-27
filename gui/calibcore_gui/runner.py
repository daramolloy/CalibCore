"""Run CalibCore via QProcess."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal


class CalibrationProcess(QObject):
    """Runs the calibration binary with cwd = workspace."""

    log_line = Signal(str)
    started = Signal()
    finished = Signal(int, str)  # exit_code, workspace str

    def __init__(self, ucc_exe: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._ucc = ucc_exe
        self._proc = QProcess(self)
        self._workspace: Path | None = None

        self._proc.readyReadStandardOutput.connect(self._on_stdout)
        self._proc.readyReadStandardError.connect(self._on_stderr)
        self._proc.finished.connect(self._on_finished)
        self._proc.started.connect(self._on_started)
        self._proc.errorOccurred.connect(self._on_error)

    def _on_started(self) -> None:
        pid = self._proc.processId()
        self.log_line.emit(f"[gui] Calibration process started (PID {pid}).")
        self.started.emit()

    def _on_error(self, error: QProcess.ProcessError) -> None:
        names = {
            QProcess.ProcessError.FailedToStart: "failed to start (check binary path and permissions)",
            QProcess.ProcessError.Crashed: "crashed",
            QProcess.ProcessError.Timedout: "timed out",
            QProcess.ProcessError.WriteError: "write error",
            QProcess.ProcessError.ReadError: "read error",
            QProcess.ProcessError.UnknownError: "unknown error",
        }
        msg = names.get(error, str(error))
        self.log_line.emit(f"[gui] Process error: {msg}")

    def _on_stdout(self) -> None:
        data = bytes(self._proc.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        for line in data.splitlines():
            self.log_line.emit(line)

    def _on_stderr(self) -> None:
        data = bytes(self._proc.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        for line in data.splitlines():
            self.log_line.emit(line)

    def _on_finished(self, code: int, _status: QProcess.ExitStatus) -> None:
        ws = str(self._workspace) if self._workspace else ""
        self.finished.emit(int(code), ws)

    def start_run(self, workspace: Path, config_yaml: Path, image_path: Path) -> None:
        if self._proc.state() != QProcess.NotRunning:
            raise RuntimeError("Calibration already running")
        self._workspace = workspace
        self._proc.setWorkingDirectory(str(workspace))
        program = str(self._ucc.resolve())
        args = [
            "--config",
            str(config_yaml.resolve()),
            "--image",
            str(image_path.resolve()),
        ]
        self._proc.setProgram(program)
        self._proc.setArguments(args)
        self.log_line.emit(f"[gui] Command: {program}")
        self.log_line.emit(
            f"[gui] Args: --config {config_yaml.name} --image {image_path.name}"
        )
        self.log_line.emit(f"[gui] Working directory: {workspace}")
        self._proc.start()

    def kill(self) -> None:
        if self._proc.state() != QProcess.NotRunning:
            self._proc.kill()
