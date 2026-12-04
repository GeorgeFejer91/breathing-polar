"""Share rendering and portable SVG serialization for the replay figures."""

from io import StringIO

import matplotlib as mpl


def figure_style(hash_salt):
    return mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "svg.fonttype": "none",
            "svg.hashsalt": hash_salt,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#717d80",
            "axes.linewidth": 0.6,
            "text.color": "#192d36",
            "xtick.color": "#324950",
            "ytick.color": "#324950",
            "lines.linewidth": 1.15,
            "path.simplify": False,
        }
    )


def save_svg(fig, output, title, description):
    buffer = StringIO()
    fig.savefig(
        buffer,
        format="svg",
        metadata={"Date": None, "Title": title, "Description": description},
    )
    # Matplotlib emits trailing spaces in path data. Keep exports identical to Git.
    lines = (line.rstrip() for line in buffer.getvalue().splitlines())
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
