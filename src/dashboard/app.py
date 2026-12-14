
from textual.app import App, ComposeResult
from textual.widgets import Header, Footer, Static, DataTable
from textual.containers import Container


class GeneWeaverDashboard(App):

    TITLE = "GeneWeaver"
    SUB_TITLE = "CRISPR Candidate Analysis Dashboard"

    CSS = """
    Screen {
        background: #101820;
    }

    #summary {
        height: 5;
        border: round #00bcd4;
        padding: 1;
        margin: 1;
    }

    DataTable {
        height: 1fr;
        border: round #00bcd4;
        margin: 1;
    }
    """

    def __init__(self, target_sequence, candidates):
        super().__init__()
        self.target_sequence = target_sequence
        self.candidates = candidates

    def compose(self) -> ComposeResult:
        yield Header()

        yield Container(
            Static(
                f"Target sequence: {self.target_sequence}\n"
                f"Total candidates: {len(self.candidates)}",
                id="summary"
            )
        )

        table = DataTable(id="candidate_table")
        table.add_columns(
            "Rank",
            "Candidate ID",
            "Start",
            "End",
            "Mismatches",
            "Match %",
            "PAM",
            "PAM Present"
        )

        yield table
        yield Footer()

    def on_mount(self):
        table = self.query_one(
            "#candidate_table",
            DataTable
        )

        for candidate in self.candidates:
            table.add_row(
                str(candidate.get("rank", "-")),
                str(candidate.get("candidate_id", "-")),
                str(candidate.get("start", "-")),
                str(candidate.get("end", "-")),
                str(candidate.get("mismatch_count", "-")),
                str(candidate.get("match_percentage", "-")),
                str(candidate.get("pam_sequence", "-")),
                str(candidate.get("pam_present", "-"))
            )


def run_dashboard(target_sequence, candidates):
    app = GeneWeaverDashboard(
        target_sequence,
        candidates
    )
    app.run()


if __name__ == "__main__":

    demo_target = "ATGCGT"

    demo_candidates = [
        {
            "rank": 1,
            "candidate_id": "C2",
            "start": 100,
            "end": 106,
            "mismatch_count": 0,
            "match_percentage": 100.0,
            "pam_sequence": "TGG",
            "pam_present": True
        },
        {
            "rank": 2,
            "candidate_id": "C1",
            "start": 200,
            "end": 206,
            "mismatch_count": 1,
            "match_percentage": 83.33,
            "pam_sequence": "AGG",
            "pam_present": True
        }
    ]

    run_dashboard(demo_target, demo_candidates)
