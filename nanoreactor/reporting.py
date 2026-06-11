from __future__ import annotations

import csv
import json
from pathlib import Path

from ase import Atoms


class Reporter:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bias_path = self.output_dir / "bias.csv"
        self._bias_file = self.bias_path.open("w", newline="")
        self._writer = None
        self.md_log_path = self.output_dir / "md.log"
        self._md_log_file = self.md_log_path.open("w")

    def write_manifest(self, manifest: dict) -> None:
        (self.output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    def write_run_summary(self, summary: dict) -> None:
        (self.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))

    def write_bias_row(self, row: dict) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._bias_file, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)
        self._bias_file.flush()

    def write_md_log_line(self, message: str) -> None:
        self._md_log_file.write(message.rstrip() + "\n")
        self._md_log_file.flush()

    def append_traj(self, atoms: Atoms) -> None:
        from ase.io import write

        write(self.output_dir / "traj.xyz", atoms, append=True)

    def write_refs(self, atoms: Atoms, references: list) -> None:
        from ase.io import write

        if not references:
            return
        images = []
        for ref in references:
            img = atoms.copy()
            if ref.shape[0] == len(img):
                img.set_positions(ref)
                images.append(img)
        if images:
            write(self.output_dir / "refs.xyz", images)

    def write_events(self, events: list[dict]) -> None:
        (self.output_dir / "events.json").write_text(json.dumps(events, indent=2, sort_keys=True))

    def write_final(self, atoms: Atoms) -> None:
        from ase.io import write

        write(self.output_dir / "final.xyz", atoms)

    def close(self) -> None:
        self._bias_file.close()
        self._md_log_file.close()
