"""
GeneWeaver Textual TUI Dashboard
Displays:
- Live GPU VRAM consumption & GPU core utilization (via nvidia-ml-py / pynvml, with CPU/RAM fallback)
- Genomic alignment progress bar
- Ranked CRISPR candidates with mutated DNA base pairs highlighted in RED
"""

import psutil
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Header, Footer, Static, DataTable, ProgressBar

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_AVAILABLE = True
except Exception:
    _NVML_AVAILABLE = False


def get_hardware_stats(device_id: int = 0) -> dict:
    """Reads live GPU VRAM / core utilization and host CPU / RAM stats."""
    cpu_pct = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()
    stats = {
        "gpu_name": "No NVIDIA GPU (CPU Fallback)",
        "gpu_util": 0.0,
        "vram_used_mb": 0.0,
        "vram_total_mb": 0.0,
        "cpu_pct": cpu_pct,
        "ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
    }

    if _NVML_AVAILABLE:
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            stats["gpu_name"] = name
            stats["gpu_util"] = float(util.gpu)
            stats["vram_used_mb"] = round(mem.used / (1024 ** 2), 1)
            stats["vram_total_mb"] = round(mem.total / (1024 ** 2), 1)
        except Exception:
            pass

    return stats


def highlight_mismatches(target_seq: str, candidate_seq: str) -> Text:
    """Returns Rich Text with matching bases in GREEN and mutated bases in RED."""
    text = Text()
    for t_base, c_base in zip(target_seq.upper(), candidate_seq.upper()):
        if t_base == c_base:
            text.append(c_base, style="bold green")
        else:
            text.append(c_base, style="bold white on red")
    return text


class GeneWeaverDashboard(App):

    TITLE = "GeneWeaver"
    SUB_TITLE = "GPU-Accelerated CRISPR Off-Target Alignment Dashboard"

    CSS = """
    Screen {
        background: #101820;
        color: #e6edf3;
    }

    #telemetry {
        height: auto;
        min-height: 5;
        border: round #00bcd4;
        padding: 0 1;
        margin: 1 1 0 1;
    }

    .metric-card {
        width: 1fr;
        padding: 0 1;
    }

    #summary-box {
        height: auto;
        min-height: 4;
        border: round #238636;
        padding: 0 1;
        margin: 1 1 0 1;
    }

    DataTable {
        height: 1fr;
        border: round #00bcd4;
        margin: 1;
    }
    """

    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, target_sequence, candidates, backend_name="CUDA / Dask", elapsed_sec=0.0):
        super().__init__()
        self.target_sequence = target_sequence
        self.candidates = candidates
        self.backend_name = backend_name
        self.elapsed_sec = elapsed_sec

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Horizontal(id="telemetry"):
            yield Static("GPU: Detecting...", id="gpu-card", classes="metric-card")
            yield Static("VRAM: Detecting...", id="vram-card", classes="metric-card")
            yield Static("CPU / RAM: Detecting...", id="cpu-card", classes="metric-card")

        with Vertical(id="summary-box"):
            yield Static(
                f"[bold cyan]Target Sequence:[/bold cyan] {self.target_sequence}  |  "
                f"[bold green]Candidates:[/bold green] {len(self.candidates)}  |  "
                f"[bold yellow]Backend:[/bold yellow] {self.backend_name} ({self.elapsed_sec:.4f}s)",
                id="summary",
            )
            yield ProgressBar(total=100, show_eta=False, id="alignment-progress")

        table = DataTable(id="candidate_table")
        table.cursor_type = "row"
        table.add_columns(
            "Rank",
            "Candidate ID",
            "Start",
            "End",
            "Alignment (Red=Mut)",
            "MM",
            "Match %",
            "PAM",
            "PAM OK",
        )

        yield table
        yield Footer()

    def on_mount(self):
        self.query_one("#alignment-progress", ProgressBar).update(progress=100)
        self.set_interval(1.0, self.refresh_telemetry)
        self.refresh_telemetry()

        table = self.query_one("#candidate_table", DataTable)

        for candidate in self.candidates[:250]:
            seq = candidate.get("sequence", "")
            aligned = (
                highlight_mismatches(self.target_sequence, seq)
                if seq
                else Text("-")
            )
            pam_seq = str(candidate.get("pam_sequence", "-"))
            pam_ok = candidate.get("pam_present", False)
            pam_text = Text(pam_seq, style="bold cyan" if pam_ok else "dim")

            table.add_row(
                str(candidate.get("rank", "-")),
                str(candidate.get("candidate_id", "-")),
                str(candidate.get("start", "-")),
                str(candidate.get("end", "-")),
                aligned,
                str(candidate.get("mismatch_count", "-")),
                str(candidate.get("match_percentage", "-")),
                pam_text,
                str(pam_ok),
            )

    def refresh_telemetry(self):
        s = get_hardware_stats()
        self.query_one("#gpu-card", Static).update(
            f"[bold cyan]GPU Core[/bold cyan]\n{s['gpu_name']}\nUtil: [bold green]{s['gpu_util']:.1f}%[/bold green]"
        )
        self.query_one("#vram-card", Static).update(
            f"[bold magenta]GPU VRAM[/bold magenta]\nUsed: {s['vram_used_mb']:.1f} MB\nTotal: {s['vram_total_mb']:.1f} MB"
        )
        self.query_one("#cpu-card", Static).update(
            f"[bold yellow]Host System[/bold yellow]\nCPU: {s['cpu_pct']:.1f}%\nRAM: {s['ram_used_gb']:.2f} / {s['ram_total_gb']:.2f} GB"
        )


def run_dashboard(target_sequence, candidates, backend_name="CUDA / Dask", elapsed_sec=0.0):
    app = GeneWeaverDashboard(
        target_sequence,
        candidates,
        backend_name=backend_name,
        elapsed_sec=elapsed_sec,
    )
    app.run()


if __name__ == "__main__":
    demo_target = "ATGCGT"
    demo_candidates = [
        {
            "rank": 1,
            "candidate_id": "C2",
            "sequence": "ATGCGT",
            "start": 100,
            "end": 106,
            "mismatch_count": 0,
            "match_percentage": 100.0,
            "pam_sequence": "TGG",
            "pam_present": True,
        },
        {
            "rank": 2,
            "candidate_id": "C1",
            "sequence": "ATGAGT",
            "start": 200,
            "end": 206,
            "mismatch_count": 1,
            "match_percentage": 83.33,
            "pam_sequence": "AGG",
            "pam_present": True,
        },
    ]
    run_dashboard(demo_target, demo_candidates)