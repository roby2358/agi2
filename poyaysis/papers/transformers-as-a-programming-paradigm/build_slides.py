#!/usr/bin/env python3
"""
Generate the 15-slide technical presentation:
"Transformers as a Programming Paradigm: Six Computational Framings"
Theme: Editorial Parchment & Indigo (16:9 widescreen, native Google Slides / PowerPoint shapes).
Focus: Strong opening, dedicated visual slide for each of the 6 framings, light/hand-waveable theory.

Usage:
    uv run --with python-pptx python3 build_slides.py
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ---------------------------------------------------------------------------
# Editorial Parchment & Indigo Palette (zero terracotta)
# ---------------------------------------------------------------------------
BG_IVORY    = RGBColor(0xFB, 0xFB, 0xF8)  # #FBFBF8 warm ivory slide canvas
SURFACE     = RGBColor(0xFF, 0xFF, 0xFF)  # #FFFFFF crisp card white
TINT_INDIGO = RGBColor(0xEE, 0xF2, 0xFF)  # #EEF2FF soft periwinkle tint
TINT_STONE  = RGBColor(0xF4, 0xF4, 0xF1)  # #F4F4F1 subtle warm stone tint
BORDER      = RGBColor(0xD6, 0xD3, 0xD1)  # #D6D3D1 warm stone hairline
INK         = RGBColor(0x1F, 0x29, 0x37)  # #1F2937 espresso-charcoal
MUTED       = RGBColor(0x57, 0x53, 0x4E)  # #57534E warm stone gray
ACCENT      = RGBColor(0x37, 0x30, 0xA3)  # #3730A3 deep indigo
ACCENT_2    = RGBColor(0x4F, 0x46, 0xE5)  # #4F46E5 royal indigo
SLATE_DARK  = RGBColor(0x33, 0x41, 0x55)  # #334155 cool slate for caveats
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)

FONT_SERIF = "Georgia"
FONT_SANS  = "Arial"
FONT_MONO  = "Courier New"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 15

OUT_PATH = Path(__file__).parent / "transformers-as-a-programming-paradigm.pptx"


# ---------------------------------------------------------------------------
# Helper primitives
# ---------------------------------------------------------------------------
def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def add_blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_IVORY
    return slide


def set_notes(slide, cues: list[str]):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = "\n".join(f"• {c}" for c in cues)


def add_rect(slide, left, top, width, height, fill_rgb=None, line_rgb=None, line_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, left, top, width, height)
    if rounded:
        try:
            shape.adjustments[0] = 0.06
        except Exception:
            pass
    if fill_rgb is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_rgb
    else:
        shape.fill.background()
    if line_rgb is not None:
        shape.line.color.rgb = line_rgb
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    return shape


def add_oval(slide, left, top, width, height, fill_rgb=None, line_rgb=None, line_pt=1.2):
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, left, top, width, height)
    if fill_rgb is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_rgb
    else:
        shape.fill.background()
    if line_rgb is not None:
        shape.line.color.rgb = line_rgb
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(slide, left, top, width, height, text="", font_name=FONT_SANS,
                font_size=14, bold=False, italic=False, color=INK,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.25):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    if text:
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_rich_bullets(slide, left, top, width, height, items: list[tuple[str, str]],
                     font_size=14.5, space_after=11, bullet_char="▪ "):
    """items: list of (bold_lead, body_text)."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.28

        r_bul = p.add_run()
        r_bul.text = bullet_char
        r_bul.font.name = FONT_SANS
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = ACCENT

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_SANS
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = ACCENT

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_SANS
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = INK
    return tb


def add_callout_box(slide, left, top, width, height, label: str, body: str,
                    fill_rgb=TINT_INDIGO, accent_rgb=ACCENT,
                    body_font=FONT_SANS, body_size=13.5, body_italic=False):
    add_rect(slide, left, top, width, height, fill_rgb=fill_rgb, line_rgb=BORDER, line_pt=0.75)
    add_rect(slide, left, top, Inches(0.07), height, fill_rgb=accent_rgb)
    tb = slide.shapes.add_textbox(left + Inches(0.18), top + Inches(0.10),
                                  width - Inches(0.28), height - Inches(0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    if label:
        p0 = tf.paragraphs[0]
        p0.space_after = Pt(4)
        r0 = p0.add_run()
        r0.text = label.upper()
        r0.font.name = FONT_MONO
        r0.font.size = Pt(9.5)
        r0.font.bold = True
        r0.font.color.rgb = accent_rgb
        p1 = tf.add_paragraph()
    else:
        p1 = tf.paragraphs[0]

    p1.line_spacing = 1.25
    r1 = p1.add_run()
    r1.text = body
    r1.font.name = body_font
    r1.font.size = Pt(body_size)
    r1.font.italic = body_italic
    r1.font.color.rgb = INK


def add_editorial_chrome(slide, slide_num: int, kicker: str, title: str, subtitle: str = ""):
    """Editorial Parchment & Indigo top rule, kicker badge, serif title, header rule, footer."""
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.06), fill_rgb=ACCENT)

    pill_w = Inches(min(max(len(kicker) * 0.095 + 0.35, 2.2), 5.6))
    add_rect(slide, Inches(0.65), Inches(0.32), pill_w, Inches(0.28), fill_rgb=TINT_INDIGO, rounded=True)
    add_textbox(slide, Inches(0.73), Inches(0.33), pill_w - Inches(0.16), Inches(0.26),
                text=kicker.upper(), font_name=FONT_MONO, font_size=9.5, bold=True, color=ACCENT,
                valign=MSO_ANCHOR.MIDDLE)

    add_textbox(slide, Inches(0.65), Inches(0.66), Inches(12.0), Inches(0.55),
                text=title, font_name=FONT_SERIF, font_size=26, bold=True, color=INK)

    header_rule_y = Inches(1.26)
    if subtitle:
        add_textbox(slide, Inches(0.65), Inches(1.18), Inches(12.0), Inches(0.34),
                    text=subtitle, font_name=FONT_SANS, font_size=13.5, color=MUTED)
        header_rule_y = Inches(1.56)

    add_rect(slide, Inches(0.65), header_rule_y, Inches(12.03), Inches(0.022), fill_rgb=INK)

    # Footer
    add_rect(slide, Inches(0.65), Inches(6.95), Inches(12.03), Inches(0.012), fill_rgb=BORDER)
    add_textbox(slide, Inches(0.65), Inches(7.02), Inches(8.5), Inches(0.30),
                text="Transformers as a Programming Paradigm  ·  Six Computational Framings",
                font_name=FONT_SANS, font_size=10, color=MUTED)
    add_textbox(slide, Inches(11.3), Inches(7.02), Inches(1.38), Inches(0.30),
                text=f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
                font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT,
                align=PP_ALIGN.RIGHT)


def style_table_cell(cell, text, font_name=FONT_SANS, font_size=11.5, bold=False,
                     color=INK, fill_rgb=None, align=PP_ALIGN.LEFT):
    if fill_rgb is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_rgb
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.10)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.06)
    cell.margin_bottom = Inches(0.06)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.15
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_mapping_strip(slide, left, top, width, rows: list[tuple[str, str]]):
    """Compact component -> metaphor mapping stack inside a right-hand diagram card."""
    row_h = Inches(0.70)
    gap = Inches(0.12)
    for idx, (comp, role) in enumerate(rows):
        y = top + idx * (row_h + gap)
        add_rect(slide, left, y, width, row_h, fill_rgb=BG_IVORY, line_rgb=BORDER, line_pt=0.8, rounded=True)
        add_rect(slide, left, y, Inches(1.55), row_h, fill_rgb=TINT_INDIGO)
        add_textbox(slide, left + Inches(0.10), y + Inches(0.08), Inches(1.35), row_h - Inches(0.16),
                    text=comp, font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT,
                    valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, left + Inches(1.70), y + Inches(0.06), width - Inches(1.82), row_h - Inches(0.12),
                    text=role, font_name=FONT_SANS, font_size=12.5, color=INK,
                    valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)


# ---------------------------------------------------------------------------
# Slide Builders (15 Slides — Opening + 6 Dedicated Cases + Light Theory)
# ---------------------------------------------------------------------------
def slide_01_title(prs):
    slide = add_blank_slide(prs)

    add_rect(slide, Inches(0), Inches(0), Inches(0.24), SLIDE_H, fill_rgb=ACCENT)
    add_rect(slide, Inches(0.24), Inches(0), SLIDE_W - Inches(0.24), Inches(0.05), fill_rgb=TINT_INDIGO)

    add_rect(slide, Inches(1.05), Inches(1.25), Inches(4.6), Inches(0.34), fill_rgb=TINT_INDIGO, rounded=True)
    add_textbox(slide, Inches(1.18), Inches(1.27), Inches(4.35), Inches(0.30),
                text="COMPUTATIONAL FOUNDATIONS · TECHNICAL TALK",
                font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(slide, Inches(1.05), Inches(1.85), Inches(10.8), Inches(1.65),
                text="Transformers as a\nProgramming Paradigm",
                font_name=FONT_SERIF, font_size=46, bold=True, color=INK, line_spacing=1.12)

    add_textbox(slide, Inches(1.05), Inches(3.68), Inches(10.4), Inches(0.65),
                text="Six Computational Framings of the Transformer Substrate",
                font_name=FONT_SANS, font_size=22, color=ACCENT)

    add_rect(slide, Inches(1.05), Inches(4.52), Inches(3.2), Inches(0.035), fill_rgb=ACCENT)

    add_textbox(slide, Inches(1.05), Inches(4.80), Inches(9.6), Inches(0.95),
                text="Once we separate a transformer's pure parallel step from its outer control-flow harness, "
                     "it stops looking like a text-prediction trick and starts looking like a general-purpose parallel computer.",
                font_name=FONT_SANS, font_size=15.5, color=MUTED, line_spacing=1.35)

    add_rect(slide, Inches(1.05), Inches(6.25), Inches(11.4), Inches(0.015), fill_rgb=BORDER)
    sections = [
        ("01", "The Step–Harness Split"),
        ("02", "Six Computational Framings"),
        ("03", "Rosetta Stone"),
        ("04", "Limits & Takeaways"),
    ]
    for i, (num, label) in enumerate(sections):
        x = Inches(1.05 + i * 2.90)
        add_textbox(slide, x, Inches(6.40), Inches(0.45), Inches(0.35),
                    text=num, font_name=FONT_MONO, font_size=11, bold=True, color=ACCENT)
        add_textbox(slide, x + Inches(0.40), Inches(6.40), Inches(2.4), Inches(0.35),
                    text=label, font_name=FONT_SANS, font_size=11.5, color=MUTED)

    set_notes(slide, [
        "Set the hook: stop thinking of transformers only as chatbots; look at the computer underneath.",
        "Main event today: the step–harness split and six concrete ways to program/think about the same architecture.",
    ])


def slide_02_motivation(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 2,
        kicker="01 · Opening",
        title="The Origin-Story Trap",
        subtitle="Transformers arrived as autoregressive language models—and that wrapper still shapes how we reason about them."
    )

    # Left: Pull-quote card
    add_rect(slide, Inches(0.65), Inches(1.92), Inches(5.35), Inches(4.68), fill_rgb=TINT_INDIGO, line_rgb=BORDER, line_pt=0.75)
    add_rect(slide, Inches(0.65), Inches(1.92), Inches(0.09), Inches(4.68), fill_rgb=ACCENT)
    add_textbox(slide, Inches(1.0), Inches(2.22), Inches(4.7), Inches(0.35),
                text="CORE REFRAMING", font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT)
    add_textbox(slide, Inches(1.0), Inches(2.68), Inches(4.7), Inches(2.35),
                text="“When we say a transformer ‘cannot loop’ or has ‘fixed depth,’ we are describing the one-shot wrapper—not the architecture itself.”",
                font_name=FONT_SERIF, font_size=21, italic=True, color=INK, line_spacing=1.35)
    add_textbox(slide, Inches(1.0), Inches(5.35), Inches(4.7), Inches(0.95),
                text="Nothing inside attention or an FFN mentions words, probabilities over text, or left-to-right generation.",
                font_name=FONT_SANS, font_size=14, color=MUTED, line_spacing=1.3)

    # Right: Three myth vs reality cards
    rows = [
        ("Assumption: No loops / fixed circuit depth",
         "A single forward pass is fixed-depth. Put a halting or convergence loop around it and you get iterative algorithms."),
        ("Assumption: Built specifically for language",
         "A transformer transforms a list of vectors in parallel. Those vectors can be database rows, graph nodes, registers, or particles."),
        ("Assumption: Only programmable by gradient descent",
         "Weights can be learned from data—or compiled directly from symbolic rules, grammars, queries, or circuits."),
    ]
    for i, (myth, reality) in enumerate(rows):
        y = Inches(1.92 + i * 1.62)
        add_rect(slide, Inches(6.35), y, Inches(6.33), Inches(1.44), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_textbox(slide, Inches(6.58), y + Inches(0.14), Inches(5.9), Inches(0.32),
                    text=myth, font_name=FONT_MONO, font_size=11.5, bold=True, color=ACCENT)
        add_textbox(slide, Inches(6.58), y + Inches(0.50), Inches(5.9), Inches(0.84),
                    text=reality, font_name=FONT_SANS, font_size=13.5, color=INK, line_spacing=1.25)

    set_notes(slide, [
        "Language modeling was the killer app, not the identity of the architecture.",
        "Preview the three mindset shifts before introducing the step–harness split.",
    ])


def slide_03_step_harness(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 3,
        kicker="01 · Step–Harness Decomposition",
        title="Separating the Parallel Step from Control Flow",
        subtitle="Peel off the outer loop and a transformer is just one pure, stateless parallel update."
    )

    # Left column: Plain-English formula box + bullets + central question
    add_callout_box(
        slide, Inches(0.65), Inches(1.88), Inches(6.30), Inches(1.00),
        label="The Pure Parallel Step",
        body="New State  =  Step(State)   =   Attention  →  FFN  (with residual adds)",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SERIF, body_size=16.5
    )

    add_rich_bullets(
        slide, Inches(0.65), Inches(3.10), Inches(6.30), Inches(2.50),
        [
            ("Stateless & parallel:", "Every slot updates at once from the current list of vectors—no hidden clock or built-in loop."),
            ("Control flow lives outside:", "Autoregressive decoding, halting loops, equilibrium solvers, sliding windows, and tool calls are all harnesses."),
            ("Same engine, different machines:", "Changing the outer harness turns the exact same block into a stream generator, a solver, or an agent."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.74), Inches(6.30), Inches(0.92),
        label="",
        body="Central Question: Once we strip away the autoregressive harness, what kind of parallel computer is the step itself?",
        fill_rgb=SURFACE, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13.5, body_italic=True
    )

    # Right column: Diagram card (clean, math-free)
    add_rect(slide, Inches(7.28), Inches(1.88), Inches(5.40), Inches(4.78), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.54), Inches(2.06), Inches(4.9), Inches(0.28),
                text="ARCHITECTURE SPLIT · ONE STEP, FOUR HARNESSES",
                font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)

    add_rect(slide, Inches(7.58), Inches(2.46), Inches(4.80), Inches(1.04), fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.75, rounded=True)
    add_textbox(slide, Inches(7.68), Inches(2.56), Inches(4.60), Inches(0.40),
                text="Pure Parallel Step", font_name=FONT_SERIF, font_size=19, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(7.68), Inches(3.00), Inches(4.60), Inches(0.38),
                text="Attention + FFN over a shared residual stream",
                font_name=FONT_SANS, font_size=12.5, color=MUTED, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(7.58), Inches(3.62), Inches(4.80), Inches(0.32),
                text="↓   wrapped in a control-flow harness   ↓",
                font_name=FONT_SANS, font_size=12.5, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

    harnesses = [
        ("Autoregressive", "Predict next token, append, repeat"),
        ("Halting Loop", "Re-run until a 'done' flag fires"),
        ("Equilibrium Solver", "Iterate until the state stops changing"),
        ("Tools & Memory", "Read/write external storage or APIs"),
    ]
    for idx, (h_name, h_desc) in enumerate(harnesses):
        r, c = divmod(idx, 2)
        px = Inches(7.58 + c * 2.46)
        py = Inches(4.04 + r * 1.24)
        add_rect(slide, px, py, Inches(2.34), Inches(1.08), fill_rgb=BG_IVORY, line_rgb=BORDER, line_pt=0.85, rounded=True)
        add_textbox(slide, px + Inches(0.14), py + Inches(0.14), Inches(2.06), Inches(0.30),
                    text=h_name, font_name=FONT_SERIF, font_size=13.5, bold=True, color=ACCENT)
        add_textbox(slide, px + Inches(0.14), py + Inches(0.48), Inches(2.06), Inches(0.50),
                    text=h_desc, font_name=FONT_SANS, font_size=11.5, color=INK, line_spacing=1.2)

    set_notes(slide, [
        "Keep this crisp: the block itself is a pure parallel state transition.",
        "Point out sliding-window harnesses too—drop old tokens to run forever in constant memory.",
    ])


def slide_04_caveats(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 4,
        kicker="01 · Keeping It Honest",
        title="Two Grounding Caveats on the Split",
        subtitle="Separating step from harness is a design insight—not a magic deployment hack."
    )

    # Card 1
    add_rect(slide, Inches(0.65), Inches(1.92), Inches(5.82), Inches(3.52), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, Inches(0.65), Inches(1.92), Inches(5.82), Inches(0.07), fill_rgb=ACCENT)
    add_textbox(slide, Inches(0.92), Inches(2.16), Inches(1.0), Inches(0.45),
                text="01", font_name=FONT_MONO, font_size=22, bold=True, color=ACCENT)
    add_textbox(slide, Inches(0.92), Inches(2.66), Inches(5.25), Inches(0.42),
                text="Pick the Harness Before Training or Compiling",
                font_name=FONT_SERIF, font_size=17.5, bold=True, color=INK)
    add_rich_bullets(
        slide, Inches(0.92), Inches(3.22), Inches(5.25), Inches(1.95),
        [
            ("Architecture vs. checkpoint:", "The split applies to the architecture class before weights are fixed."),
            ("No drop-in swap:", "An LLM trained for next-token prediction won't magically work if you wrap it in a fixed-point loop."),
        ],
        font_size=13.5, space_after=10
    )

    # Card 2
    add_rect(slide, Inches(6.86), Inches(1.92), Inches(5.82), Inches(3.52), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, Inches(6.86), Inches(1.92), Inches(5.82), Inches(0.07), fill_rgb=SLATE_DARK)
    add_textbox(slide, Inches(7.13), Inches(2.16), Inches(1.0), Inches(0.45),
                text="02", font_name=FONT_MONO, font_size=22, bold=True, color=SLATE_DARK)
    add_textbox(slide, Inches(7.13), Inches(2.66), Inches(5.25), Inches(0.42),
                text="Looping Alone Doesn't Give Infinite Memory",
                font_name=FONT_SERIF, font_size=17.5, bold=True, color=INK)
    add_rich_bullets(
        slide, Inches(7.13), Inches(3.22), Inches(5.25), Inches(1.95),
        [
            ("Finite state:", "Looping a fixed-width, finite-precision block is still a finite-state machine."),
            ("Growing workspace:", "General-purpose unbounded computation still needs a growing context window or external memory."),
        ],
        font_size=13.5, space_after=10
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.72), Inches(12.03), Inches(0.92),
        label="Now the Fun Part",
        body="With those two guardrails in place, let's look inside the step itself: six different fields look at the exact same transformer and see six different machines.",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=14
    )

    set_notes(slide, [
        "Acknowledge the boundaries upfront so the framing feels grounded, not hyped.",
        "Smooth segue into the main event: the six computational framings.",
    ])


def slide_05_six_framings_overview(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 5,
        kicker="02 · The Six Cases",
        title="Six Machines Inside the Exact Same Architecture",
        subtitle="Each lens highlights a different set of programming idioms—and makes different behaviors immediately obvious."
    )

    cards = [
        ("01", "Parallel CAM + SIMD ALU", "Computer Architecture",
         "Wide register files, one-step parallel memory lookup, and lockstep arithmetic."),
        ("02", "Differentiable Relational DB", "Database Theory",
         "Rows, typed columns, soft self-joins, GROUP BY aggregations, and row filters."),
        ("03", "Blackboard Rule Engine", "Classical AI",
         "An additive pub/sub workspace where independent specialist rules fire in parallel."),
        ("04", "Soft FPGA", "Reconfigurable Hardware",
         "Programmable routing fabric + logic lookup tables; SGD as place-and-route."),
        ("05", "Dynamic-Topology Graph", "Distributed Systems",
         "Nodes that invent their own communication edges on the fly and pass messages."),
        ("06", "Interacting Particle System", "Physics & Dynamics",
         "Particles pulled together by pairwise forces, settling into clusters and attractors."),
    ]

    for idx, (num, name, domain, desc) in enumerate(cards):
        r, c = divmod(idx, 3)
        x = Inches(0.65 + c * 4.10)
        y = Inches(1.88 + r * 2.48)
        add_rect(slide, x, y, Inches(3.83), Inches(2.24), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, x, y, Inches(3.83), Inches(0.06), fill_rgb=ACCENT if idx % 2 == 0 else ACCENT_2)
        add_textbox(slide, x + Inches(0.18), y + Inches(0.16), Inches(0.55), Inches(0.32),
                    text=num, font_name=FONT_MONO, font_size=12, bold=True, color=ACCENT)
        add_textbox(slide, x + Inches(0.62), y + Inches(0.18), Inches(3.05), Inches(0.28),
                    text=domain, font_name=FONT_SANS, font_size=10.5, color=MUTED)
        add_textbox(slide, x + Inches(0.18), y + Inches(0.56), Inches(3.48), Inches(0.42),
                    text=name, font_name=FONT_SERIF, font_size=15.5, bold=True, color=INK)
        add_textbox(slide, x + Inches(0.18), y + Inches(1.06), Inches(3.48), Inches(1.05),
                    text=desc, font_name=FONT_SANS, font_size=13, color=MUTED, line_spacing=1.28)

    set_notes(slide, [
        "Give a 15-second roadmap of the six cases—each gets its own slide next.",
        "Emphasize: same weights, same forward pass, six radically different mental models.",
    ])


def slide_06_case1_cam(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 6,
        kicker="Case 1 of 6 · Computer Architecture",
        title="Content-Addressable Parallel Computer",
        subtitle="A fixed-depth parallel dataflow machine: register files + CAM gather + SIMD ALU (RASP / Tracr)."
    )

    # Left: Explanation bullets + insight
    add_rich_bullets(
        slide, Inches(0.65), Inches(1.94), Inches(6.05), Inches(3.55),
        [
            ("Wide register files:", "Each sequence slot holds a bundle of typed registers (the residual vector)."),
            ("Parallel CAM gather (Attention):", "Every slot broadcasts a query at once and pulls matching values from all other slots in a single parallel step."),
            ("SIMD ALU (FFN):", "Runs the exact same local arithmetic or lookup routine across every slot in lockstep."),
            ("Depth = sequential fetches:", "Layer count is how many data-dependent memory lookups you can chain; add a loop and you get a parallel RAM computer."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.68), Inches(6.05), Inches(0.98),
        label="What This Framing Makes Obvious",
        body="Transformers are naturally wide-and-shallow parallel machines—great at simultaneous lookups, bottlenecked only by how many sequential hops you stack.",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13.5
    )

    # Right: Visual hardware block diagram
    add_rect(slide, Inches(7.05), Inches(1.90), Inches(5.63), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.30), Inches(2.08), Inches(5.15), Inches(0.28),
                text="HARDWARE VIEW · ONE TRANSFORMER LAYER", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)

    # Row of 4 register slots
    for i in range(4):
        sx = Inches(7.35 + i * 1.28)
        add_rect(slide, sx, Inches(2.48), Inches(1.12), Inches(0.68), fill_rgb=BG_IVORY, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_textbox(slide, sx, Inches(2.54), Inches(1.12), Inches(0.26),
                    text=f"Slot {i+1}", font_name=FONT_MONO, font_size=10, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
        add_textbox(slide, sx, Inches(2.80), Inches(1.12), Inches(0.28),
                    text="Registers", font_name=FONT_SANS, font_size=10.5, color=MUTED, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(7.30), Inches(3.22), Inches(5.15), Inches(0.28),
                text="↓  all slots broadcast queries simultaneously  ↓",
                font_name=FONT_SANS, font_size=11.5, color=ACCENT, align=PP_ALIGN.CENTER)

    # CAM Gather bar
    add_rect(slide, Inches(7.35), Inches(3.56), Inches(5.03), Inches(0.84), fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.5, rounded=True)
    add_textbox(slide, Inches(7.45), Inches(3.64), Inches(4.83), Inches(0.32),
                text="ATTENTION  =  Parallel CAM Gather", font_name=FONT_SERIF, font_size=14.5, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(7.45), Inches(3.98), Inches(4.83), Inches(0.30),
                text="Match keys by content → pull weighted values in O(1) depth",
                font_name=FONT_SANS, font_size=11.5, color=INK, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(7.30), Inches(4.46), Inches(5.15), Inches(0.28),
                text="↓  local lockstep compute per slot  ↓",
                font_name=FONT_SANS, font_size=11.5, color=ACCENT, align=PP_ALIGN.CENTER)

    # SIMD ALU bar
    add_rect(slide, Inches(7.35), Inches(4.80), Inches(5.03), Inches(0.84), fill_rgb=TINT_STONE, line_rgb=SLATE_DARK, line_pt=1.2, rounded=True)
    add_textbox(slide, Inches(7.45), Inches(4.88), Inches(4.83), Inches(0.32),
                text="FFN  =  SIMD ALU", font_name=FONT_SERIF, font_size=14.5, bold=True, color=INK, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(7.45), Inches(5.22), Inches(4.83), Inches(0.30),
                text="Same local arithmetic / table lookup on every slot at once",
                font_name=FONT_SANS, font_size=11.5, color=MUTED, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(7.35), Inches(5.86), Inches(5.03), Inches(0.55),
                text="Formalized in RASP (Weiss et al., 2021) and compiled to real weights by Tracr (Lindner et al., 2023).",
                font_name=FONT_MONO, font_size=10, color=MUTED, line_spacing=1.25)

    set_notes(slide, [
        "Analogy: a SIMD machine where every core also has a built-in content-addressable memory bus.",
        "Mention RASP / Tracr—people actually write RASP programs and compile them directly into transformer weights.",
    ])


def slide_07_case2_database(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 7,
        kicker="Case 2 of 6 · Database Theory",
        title="Differentiable Relational Database",
        subtitle="Every forward pass is a pipeline of parallel SQL-style queries over an in-memory table."
    )

    # Left: Bullets + insight
    add_rich_bullets(
        slide, Inches(0.65), Inches(1.94), Inches(5.85), Inches(3.55),
        [
            ("Tokens are rows:", "Each sequence position is a tuple; orthogonal subspaces act as typed columns."),
            ("Attention = soft self-join:", "Queries specify the JOIN condition, keys are the index, values are payload columns, and softmax does a GROUP BY aggregate."),
            ("FFN = WHERE & computed columns:", "Filters rows and computes new fields per row."),
            ("Autoregression = INSERT INTO:", "Appends one newly derived row to the table on every step."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.68), Inches(5.85), Inches(0.98),
        label="What This Framing Makes Obvious",
        body="In-context lookup, induction heads, and multi-hop reasoning aren't mysterious—they are just 1-hop and 2-hop relational joins.",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13.5
    )

    # Right: Visual SQL / Table diagram
    add_rect(slide, Inches(6.85), Inches(1.90), Inches(5.83), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.10), Inches(2.08), Inches(5.35), Inches(0.28),
                text="IN-MEMORY TABLE · TOKENS AS ROWS, SUBSPACES AS COLUMNS",
                font_name=FONT_MONO, font_size=9.5, bold=True, color=MUTED)

    # Mini table inside right card
    tbl_shape = slide.shapes.add_table(4, 4, Inches(7.10), Inches(2.44), Inches(5.33), Inches(1.72))
    tbl = tbl_shape.table
    for ci, w in enumerate([Inches(0.95), Inches(1.35), Inches(1.45), Inches(1.58)]):
        tbl.columns[ci].width = w
    t_headers = ["row_id", "col_key", "col_type", "col_payload"]
    t_rows = [
        ["pos 1", "Alice", "SUBJECT", "→ lookup"],
        ["pos 2", "knows", "VERB", "→ relation"],
        ["pos 3", "Bob", "OBJECT", "→ target"],
    ]
    for ci, h in enumerate(t_headers):
        style_table_cell(tbl.cell(0, ci), h, font_name=FONT_MONO, font_size=10, bold=True, color=WHITE, fill_rgb=ACCENT)
    for ri, row in enumerate(t_rows, start=1):
        for ci, val in enumerate(row):
            style_table_cell(tbl.cell(ri, ci), val, font_name=FONT_SANS, font_size=11,
                             bold=(ci == 0), color=INK, fill_rgb=BG_IVORY if ri % 2 else SURFACE)

    # Pseudo-SQL box below table
    add_rect(slide, Inches(7.10), Inches(4.36), Inches(5.33), Inches(2.05), fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.0, rounded=True)
    add_textbox(slide, Inches(7.28), Inches(4.46), Inches(4.98), Inches(0.26),
                text="ONE LAYER AS A RELATIONAL QUERY", font_name=FONT_MONO, font_size=9.5, bold=True, color=ACCENT)
    sql_text = (
        "SELECT  AGG(b.payload)     -- Attention (V + softmax)\n"
        "FROM    tokens a JOIN tokens b\n"
        "  ON    match(a.query, b.key) -- Q · K similarity\n"
        "WHERE   local_predicate(a) -- FFN row filter"
    )
    add_textbox(slide, Inches(7.28), Inches(4.78), Inches(4.98), Inches(1.52),
                text=sql_text, font_name=FONT_MONO, font_size=11.5, color=INK, line_spacing=1.35)

    set_notes(slide, [
        "Walk through the SQL snippet—database engineers immediately click with transformers once they see this.",
        "Point out that multi-head attention is just running multiple parallel JOINs in one pass.",
    ])


def slide_08_case3_blackboard(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 8,
        kicker="Case 3 of 6 · Classical AI",
        title="Blackboard / Publish–Subscribe Rule Engine",
        subtitle="The additive residual stream is a shared workspace watched by independent specialist rules."
    )

    # Left: Bullets + insight
    add_rich_bullets(
        slide, Inches(0.65), Inches(1.94), Inches(5.95), Inches(3.55),
        [
            ("Classical AI roots:", "Echoes Hearsay-II blackboard systems—a shared board partitioned into named channels."),
            ("Additive pub/sub bus:", "Every head and FFN reads from selected channels and adds its result back onto the board."),
            ("No central scheduler:", "Independent specialist modules fire in parallel whenever their preconditions appear."),
            ("Clean coexistence:", "Multiple circuits can share the same residual bus as long as they write to non-overlapping channels."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.68), Inches(5.95), Inches(0.98),
        label="What This Framing Makes Obvious",
        body="A transformer doesn't pass data along a single rigid pipeline—it broadcasts facts onto a shared bus that any downstream head can subscribe to.",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13.5
    )

    # Right: Blackboard bus diagram
    add_rect(slide, Inches(6.95), Inches(1.90), Inches(5.73), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.20), Inches(2.08), Inches(5.25), Inches(0.28),
                text="RESIDUAL STREAM AS A SHARED PUB / SUB BUS", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)

    # Central horizontal bus bar
    add_rect(slide, Inches(7.20), Inches(3.72), Inches(5.23), Inches(0.86), fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.6, rounded=True)
    add_textbox(slide, Inches(7.30), Inches(3.80), Inches(5.03), Inches(0.32),
                text="SHARED RESIDUAL BLACKBOARD", font_name=FONT_SERIF, font_size=14, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(7.30), Inches(4.14), Inches(5.03), Inches(0.32),
                text="[ Topic A: Syntax ]   [ Topic B: Facts ]   [ Topic C: State ]",
                font_name=FONT_MONO, font_size=10.5, color=INK, align=PP_ALIGN.CENTER)

    # Top specialist rules (Readers / Triggers)
    top_rules = [
        ("Head 1", "Watches Topic A\nPosts to Topic C"),
        ("Head 2", "Watches Topic B\nPosts to Topic C"),
        ("FFN Rule", "Combines A + B\nPosts delta"),
    ]
    for i, (r_title, r_desc) in enumerate(top_rules):
        rx = Inches(7.20 + i * 1.78)
        add_rect(slide, rx, Inches(2.48), Inches(1.66), Inches(0.92), fill_rgb=BG_IVORY, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_textbox(slide, rx + Inches(0.08), Inches(2.54), Inches(1.50), Inches(0.28),
                    text=r_title, font_name=FONT_SERIF, font_size=12.5, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
        add_textbox(slide, rx + Inches(0.08), Inches(2.84), Inches(1.50), Inches(0.50),
                    text=r_desc, font_name=FONT_SANS, font_size=10.5, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.15)
        add_textbox(slide, rx, Inches(3.40), Inches(1.66), Inches(0.30),
                    text="↕", font_name=FONT_SANS, font_size=14, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

    # Bottom note inside diagram
    add_rect(slide, Inches(7.20), Inches(4.86), Inches(5.23), Inches(1.50), fill_rgb=TINT_STONE, line_rgb=BORDER, line_pt=0.8, rounded=True)
    add_textbox(slide, Inches(7.38), Inches(4.98), Inches(4.88), Inches(0.28),
                text="KEY PROPERTY: STRICTLY ADDITIVE WRITES", font_name=FONT_MONO, font_size=10, bold=True, color=SLATE_DARK)
    add_textbox(slide, Inches(7.38), Inches(5.30), Inches(4.88), Inches(0.95),
                text="Modules don't overwrite the board—they add deltas onto it.\n\nGreat for composing independent specialists; later we'll see why trained models sometimes blur these topic boundaries.",
                font_name=FONT_SANS, font_size=12, color=INK, line_spacing=1.25)

    set_notes(slide, [
        "Great bridge to classic AI: Hearsay-II (1970s) invented the blackboard pattern; residual streams rediscovered it.",
        "Foreshadow Slide 13: additive writes are a double-edged sword if modules share channels.",
    ])


def slide_09_case4_fpga(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 9,
        kicker="Case 4 of 6 · Reconfigurable Hardware",
        title="Soft FPGA (Programmable Interconnect + LUTs)",
        subtitle="At the circuit level, a transformer is a differentiable Field-Programmable Gate Array."
    )

    # Left: Bullets + insight
    add_rich_bullets(
        slide, Inches(0.65), Inches(1.94), Inches(5.95), Inches(3.55),
        [
            ("Programmable interconnect:", "Attention projection matrices route signals across positions and between channels—just like FPGA wiring fabric."),
            ("Programmable logic blocks:", "ReLU FFNs act as lookup tables (LUTs) implementing exact boolean gates, thresholds, and arithmetic."),
            ("Gradient descent = place-and-route:", "Training continuously searches over wiring and gate configurations."),
            ("Analytical compilation = flashing a bitstream:", "You can bypass training and write an exact circuit directly into the weights."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.68), Inches(5.95), Inches(0.98),
        label="What This Framing Makes Obvious",
        body="Tiny transformers can run exact deterministic programs—parsers, PRNGs, perfect game engines—when you flash the bitstream instead of hoping SGD stumbles onto it.",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13.5
    )

    # Right: Two-path FPGA programming card
    add_rect(slide, Inches(6.95), Inches(1.90), Inches(5.73), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.20), Inches(2.08), Inches(5.25), Inches(0.28),
                text="TWO WAYS TO PROGRAM THE SAME FABRIC", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)

    add_mapping_strip(slide, Inches(7.20), Inches(2.48), Inches(5.23), [
        ("Interconnect", "Attention weights wire signals across slots & channels"),
        ("Logic / LUTs", "ReLU FFNs build exact gates, intervals & XORs"),
    ])

    # Contrast boxes at bottom of card
    add_rect(slide, Inches(7.20), Inches(4.18), Inches(2.52), Inches(2.18), fill_rgb=TINT_STONE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.35), Inches(4.32), Inches(2.22), Inches(0.32),
                text="Via Gradient Descent", font_name=FONT_SERIF, font_size=13.5, bold=True, color=SLATE_DARK)
    add_textbox(slide, Inches(7.35), Inches(4.68), Inches(2.22), Inches(0.32),
                text="Soft Place-and-Route", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)
    add_textbox(slide, Inches(7.35), Inches(5.06), Inches(2.22), Inches(1.15),
                text="Learns fuzzy, statistical circuits from examples. Struggles with brittle exact logic.",
                font_name=FONT_SANS, font_size=12, color=INK, line_spacing=1.25)

    add_rect(slide, Inches(9.91), Inches(4.18), Inches(2.52), Inches(2.18), fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.2, rounded=True)
    add_textbox(slide, Inches(10.06), Inches(4.32), Inches(2.22), Inches(0.32),
                text="Via Compilation", font_name=FONT_SERIF, font_size=13.5, bold=True, color=ACCENT)
    add_textbox(slide, Inches(10.06), Inches(4.68), Inches(2.22), Inches(0.32),
                text="Flash a Bitstream", font_name=FONT_MONO, font_size=10, bold=True, color=ACCENT)
    add_textbox(slide, Inches(10.06), Inches(5.06), Inches(2.22), Inches(1.15),
                text="Writes exact wiring & LUT weights analytically. Zero training, zero error.",
                font_name=FONT_SANS, font_size=12, color=INK, line_spacing=1.25)

    set_notes(slide, [
        "Great moment to mention concrete poyaysis experiments if you want (e.g. compiled xorshift32 PRNG or 2,362-param perfect Tic-Tac-Toe).",
        "Emphasize: same FPGA chip, two completely different ways to load a program onto it.",
    ])


def slide_10_case5_graph(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 10,
        kicker="Case 5 of 6 · Distributed Systems",
        title="Dynamic-Topology Graph Computer",
        subtitle="Unlike standard Graph Neural Networks, a transformer invents its own edges on every single step."
    )

    # Left: Bullets + insight
    add_rich_bullets(
        slide, Inches(0.65), Inches(1.94), Inches(5.95), Inches(3.55),
        [
            ("No fixed input graph:", "Standard GNNs only pass messages along edges you hand them up front."),
            ("Emergent routing:", "Attention dynamically computes who talks to whom based on each node's current state."),
            ("Synchronous rounds:", "Every layer runs one global round of distributed message passing across that emergent graph."),
            ("Natural looped protocols:", "Wrap it in a loop and it expresses belief propagation, shortest paths, constraint solving, and unification."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.68), Inches(5.95), Inches(0.98),
        label="What This Framing Makes Obvious",
        body="Attention lets nodes dynamically re-wire their own communication topology as the computation unfolds—ideal for routing, matching, and distributed consensus.",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13.5
    )

    # Right: Fixed GNN vs Dynamic Transformer Graph comparison card
    add_rect(slide, Inches(6.95), Inches(1.90), Inches(5.73), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.20), Inches(2.08), Inches(5.25), Inches(0.28),
                text="STATIC GNN  VS.  DYNAMIC TRANSFORMER GRAPH", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED)

    # Top box: Static GNN
    add_rect(slide, Inches(7.20), Inches(2.48), Inches(5.23), Inches(1.55), fill_rgb=TINT_STONE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.40), Inches(2.60), Inches(4.85), Inches(0.32),
                text="Standard GNN · Fixed Topology", font_name=FONT_SERIF, font_size=14, bold=True, color=SLATE_DARK)
    add_textbox(slide, Inches(7.40), Inches(2.96), Inches(4.85), Inches(0.92),
                text="Edges are frozen before computation starts.\nNodes can only talk to pre-defined neighbors; long-range hops require many layers.",
                font_name=FONT_SANS, font_size=12.5, color=MUTED, line_spacing=1.28)

    # Bottom box: Transformer dynamic graph
    add_rect(slide, Inches(7.20), Inches(4.24), Inches(5.23), Inches(2.14), fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.3, rounded=True)
    add_textbox(slide, Inches(7.40), Inches(4.38), Inches(4.85), Inches(0.32),
                text="Transformer · State-Driven Emergent Edges", font_name=FONT_SERIF, font_size=14, bold=True, color=ACCENT)
    add_textbox(slide, Inches(7.40), Inches(4.76), Inches(4.85), Inches(0.82),
                text="Layer 1 connects nodes by syntax; Layer 2 re-wires by entity; Layer 3 routes by goal—all on the fly.",
                font_name=FONT_SANS, font_size=12.5, color=INK, line_spacing=1.28)

    # Mini protocol pills
    protos = ["Belief Propagation", "Shortest Paths", "Constraint Solving"]
    for i, p_lbl in enumerate(protos):
        px = Inches(7.38 + i * 1.66)
        add_rect(slide, px, Inches(5.76), Inches(1.54), Inches(0.42), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.8, rounded=True)
        add_textbox(slide, px, Inches(5.78), Inches(1.54), Inches(0.38),
                    text=p_lbl, font_name=FONT_SANS, font_size=10, bold=True, color=ACCENT,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    set_notes(slide, [
        "Contrast with GNNs: in a transformer, the graph is an output of the current state, not an input.",
        "This is why looped transformers map cleanly onto distributed fixed-point algorithms.",
    ])


def slide_11_case6_particles(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 11,
        kicker="Case 6 of 6 · Physics & Dynamical Systems",
        title="Interacting Particle System",
        subtitle="Zoom out to continuous depth and tokens behave like particles drifting toward shared attractors."
    )

    # Left: Bullets + insight (zero ODE equations!)
    add_rich_bullets(
        slide, Inches(0.65), Inches(1.94), Inches(5.95), Inches(3.55),
        [
            ("Tokens as particles:", "Each token is a point moving through a high-dimensional space as layers progress."),
            ("Attention = pairwise force:", "Acts like gravity or mean-field coupling, pulling semantically aligned particles toward one another."),
            ("FFN = external potential field:", "Pushes each particle independently according to its own coordinates."),
            ("Inference = settling into attractors:", "Explains why clustering, phase transitions, and synchronization emerge naturally in deep or looped models."),
        ],
        font_size=14.5, space_after=12
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.68), Inches(5.95), Inches(0.98),
        label="What This Framing Makes Obvious",
        body="Computation doesn't have to look like discrete instructions—it can also look like an energy landscape where answers are stable attractors (Geshkovski et al., 2023).",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SANS, body_size=13.5
    )

    # Right: Visual particle clustering diagram (Start -> Depth -> Clusters)
    add_rect(slide, Inches(6.95), Inches(1.90), Inches(5.73), Inches(4.76), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.20), Inches(2.08), Inches(5.25), Inches(0.28),
                text="DEPTH AS TIME · FROM SCATTERED TOKENS TO CLUSTERS", font_name=FONT_MONO, font_size=9.5, bold=True, color=MUTED)

    # Left sub-panel: Early layers (scattered)
    add_rect(slide, Inches(7.20), Inches(2.48), Inches(2.35), Inches(2.25), fill_rgb=BG_IVORY, line_rgb=BORDER, line_pt=0.85, rounded=True)
    add_textbox(slide, Inches(7.28), Inches(2.56), Inches(2.19), Inches(0.28),
                text="Layer 0 (Input)", font_name=FONT_MONO, font_size=10, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    scattered = [(7.52, 3.00), (8.85, 3.12), (7.95, 3.55), (8.98, 3.92), (7.55, 4.18), (8.35, 4.25), (8.20, 3.05)]
    for px, py in scattered:
        add_oval(slide, Inches(px), Inches(py), Inches(0.18), Inches(0.18), fill_rgb=ACCENT_2, line_rgb=ACCENT, line_pt=0.8)

    # Middle arrow
    add_textbox(slide, Inches(9.58), Inches(3.38), Inches(0.48), Inches(0.45),
                text="→", font_name=FONT_SERIF, font_size=24, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

    # Right sub-panel: Deep layers (clustered attractors)
    add_rect(slide, Inches(10.08), Inches(2.48), Inches(2.35), Inches(2.25), fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.0, rounded=True)
    add_textbox(slide, Inches(10.16), Inches(2.56), Inches(2.19), Inches(0.28),
                text="Deep Layers (Attractors)", font_name=FONT_MONO, font_size=9.5, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    # Two tight clusters
    cluster1 = [(10.52, 3.18), (10.70, 3.24), (10.58, 3.36), (10.74, 3.38)]
    cluster2 = [(11.55, 4.02), (11.72, 4.08), (11.60, 4.20)]
    for px, py in cluster1 + cluster2:
        add_oval(slide, Inches(px), Inches(py), Inches(0.18), Inches(0.18), fill_rgb=ACCENT, line_rgb=WHITE, line_pt=0.6)

    # Force summary below
    add_mapping_strip(slide, Inches(7.20), Inches(4.92), Inches(5.23), [
        ("Attention", "Long-range attraction between aligned particles"),
        ("FFN", "Local potential field shaping each particle's path"),
    ])

    set_notes(slide, [
        "No need for differential equations—just paint the physical picture of tokens drifting into metastable clusters.",
        "This bridges discrete computer-science framings (Cases 1–5) to continuous physics intuition (Case 6).",
    ])


def slide_12_rosetta_stone(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 12,
        kicker="03 · Unifying View",
        title="Rosetta Stone Across All Six Framings",
        subtitle="Every row translates the exact same transformer parts into a different field's vocabulary."
    )

    headers = ["Framing", "Token Slot", "Residual Stream", "Attention", "FFN", "Loop / Harness"]
    rows = [
        ["Parallel CAM", "Processor slot", "Register file", "Parallel CAM gather", "SIMD ALU", "Parallel RAM loop"],
        ["Relational DB", "Table row", "Typed columns", "Soft self-join / GROUP BY", "Row WHERE / compute", "INSERT / recursive CTE"],
        ["Blackboard AI", "Workspace cell", "Pub/sub channels", "Cross-cell rule trigger", "Local production rule", "Agenda / rule cycle"],
        ["Soft FPGA", "Tile / time slice", "Wire bundle", "Programmable interconnect", "Logic block / LUT", "Clocked sequential circuit"],
        ["Graph Computer", "Graph node", "Node state", "Emergent edge routing", "Local state update", "Fixed-point protocol"],
        ["Particle System", "Particle", "Position in space", "Pairwise interaction force", "External potential field", "Trajectory to attractor"],
    ]

    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(0.65), Inches(1.88), Inches(12.03), Inches(4.78))
    table = table_shape.table

    col_widths = [Inches(1.85), Inches(1.68), Inches(1.82), Inches(2.38), Inches(2.15), Inches(2.15)]
    for c_idx, w in enumerate(col_widths):
        table.columns[c_idx].width = w

    for c_idx, h in enumerate(headers):
        style_table_cell(table.cell(0, c_idx), h, font_name=FONT_MONO, font_size=10.5, bold=True, color=WHITE, fill_rgb=ACCENT)

    for r_idx, row in enumerate(rows, start=1):
        bg = SURFACE if r_idx % 2 == 1 else TINT_INDIGO
        for c_idx, val in enumerate(row):
            is_first = (c_idx == 0)
            style_table_cell(
                table.cell(r_idx, c_idx), val,
                font_name=FONT_SERIF if is_first else FONT_SANS,
                font_size=12 if is_first else 11.5,
                bold=is_first,
                color=ACCENT if is_first else INK,
                fill_rgb=bg
            )

    set_notes(slide, [
        "Let the audience linger here—this is the centerpiece takeaway slide of the talk.",
        "Quick segue: 'There's a nice mathematical backbone behind this; I'll skip the category-theory formalism and give you the 3 concrete predictions it makes.'",
    ])


def slide_13_theory_predictions(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 13,
        kicker="04 · What the Theory Predicts (Math-Light)",
        title="Three Real Constraints Hidden in the Architecture",
        subtitle="Under the hood, the formal algebra earns its keep by predicting concrete quirks—not just naming things."
    )

    cards = [
        ("01", "Softmax Averages—It Doesn't Count",
         "Softmax turns attention into a weighted average (a barycenter), which forgets total mass.",
         "Attending uniformly to 3 matches produces the exact same output as attending to 300 matches.",
         "Workaround: use a BOS/anchor token, fixed length, or unnormalized scoring."),
        ("02", "Residual Writes Add—They Don't Overwrite",
         "Residual blocks accumulate deltas rather than cleanly replacing a register.",
         "In trained models, global LayerNorm and feature superposition also bleed across channels.",
         "Workaround: isolate channels and avoid shared LayerNorm when mixing modules."),
        ("03", "Not All Loops Are the Same",
         "Halting loops (run until 'done') are structurally different from equilibrium loops (run until convergence).",
         "And sampled generation bakes randomness directly into the step-by-step stream.",
         "Workaround: match the training objective to the exact loop behavior you want."),
    ]

    for i, (num, heading, lead, example, fix) in enumerate(cards):
        x = Inches(0.65 + i * 4.10)
        add_rect(slide, x, Inches(1.88), Inches(3.83), Inches(4.80), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, x, Inches(1.88), Inches(3.83), Inches(0.07), fill_rgb=ACCENT if i != 1 else SLATE_DARK)

        add_textbox(slide, x + Inches(0.20), Inches(2.08), Inches(0.75), Inches(0.40),
                    text=num, font_name=FONT_MONO, font_size=19, bold=True, color=ACCENT)
        add_textbox(slide, x + Inches(0.20), Inches(2.54), Inches(3.43), Inches(0.66),
                    text=heading, font_name=FONT_SERIF, font_size=15.5, bold=True, color=INK, line_spacing=1.18)
        add_textbox(slide, x + Inches(0.20), Inches(3.28), Inches(3.43), Inches(0.95),
                    text=lead, font_name=FONT_SANS, font_size=12.5, color=INK, line_spacing=1.25)
        add_textbox(slide, x + Inches(0.20), Inches(4.26), Inches(3.43), Inches(1.00),
                    text=example, font_name=FONT_SANS, font_size=12.5, italic=True, color=MUTED, line_spacing=1.25)

        add_rect(slide, x + Inches(0.16), Inches(5.46), Inches(3.51), Inches(1.04), fill_rgb=TINT_INDIGO, rounded=True)
        add_textbox(slide, x + Inches(0.26), Inches(5.54), Inches(3.31), Inches(0.88),
                    text=fix, font_name=FONT_SANS, font_size=11.5, color=ACCENT, line_spacing=1.22, valign=MSO_ANCHOR.MIDDLE)

    set_notes(slide, [
        "Hand-wave friendly slide: you don't need to say 'Eilenberg-Moore algebra' or 'Elgot iteration' unless someone asks in Q&A.",
        "The '3 matches vs 300 matches' example always lands well with any audience.",
    ])


def slide_14_learning_vs_compiling(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 14,
        kicker="04 · Two Ways to Program",
        title="Expressivity vs. Learnability",
        subtitle="Asking 'can a transformer represent this?' is a completely different question from 'can SGD find it?'"
    )

    # Top clean diagram: Symbolic Spec --Compile--> Weight Space <--Train-- Data & Gradients
    box_y = Inches(1.96)
    box_h = Inches(1.22)

    add_rect(slide, Inches(0.65), box_y, Inches(3.20), box_h, fill_rgb=SURFACE, line_rgb=ACCENT, line_pt=1.2, rounded=True)
    add_textbox(slide, Inches(0.78), box_y + Inches(0.16), Inches(2.94), Inches(0.36),
                text="Symbolic Spec", font_name=FONT_SERIF, font_size=16.5, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(0.78), box_y + Inches(0.56), Inches(2.94), Inches(0.50),
                text="Grammars, queries,\ncircuits, exact rules", font_name=FONT_SANS, font_size=12, color=MUTED, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(3.88), box_y + Inches(0.18), Inches(1.20), Inches(0.30),
                text="Compile", font_name=FONT_MONO, font_size=10.5, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(3.88), box_y + Inches(0.46), Inches(1.20), Inches(0.36),
                text="─────→", font_name=FONT_MONO, font_size=14, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

    add_rect(slide, Inches(5.11), box_y, Inches(3.11), box_h, fill_rgb=TINT_INDIGO, line_rgb=ACCENT, line_pt=1.8, rounded=True)
    add_textbox(slide, Inches(5.22), box_y + Inches(0.16), Inches(2.89), Inches(0.38),
                text="Transformer Weights", font_name=FONT_SERIF, font_size=16.5, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(5.22), box_y + Inches(0.58), Inches(2.89), Inches(0.48),
                text="All valid programs the\narchitecture can express", font_name=FONT_SANS, font_size=12, color=INK, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(8.25), box_y + Inches(0.18), Inches(1.20), Inches(0.30),
                text="SGD / Data", font_name=FONT_MONO, font_size=10.5, bold=True, color=SLATE_DARK, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(8.25), box_y + Inches(0.46), Inches(1.20), Inches(0.36),
                text="←─────", font_name=FONT_MONO, font_size=14, bold=True, color=SLATE_DARK, align=PP_ALIGN.CENTER)

    add_rect(slide, Inches(9.48), box_y, Inches(3.20), box_h, fill_rgb=SURFACE, line_rgb=SLATE_DARK, line_pt=1.2, rounded=True)
    add_textbox(slide, Inches(9.61), box_y + Inches(0.16), Inches(2.94), Inches(0.36),
                text="Gradient Learning", font_name=FONT_SERIF, font_size=16.5, bold=True, color=SLATE_DARK, align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(9.61), box_y + Inches(0.56), Inches(2.94), Inches(0.50),
                text="Statistical patterns,\nfuzzy generalization", font_name=FONT_SANS, font_size=12, color=MUTED, align=PP_ALIGN.CENTER)

    # Two concise cards below
    add_rect(slide, Inches(0.65), Inches(3.48), Inches(5.82), Inches(2.02), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(0.90), Inches(3.66), Inches(5.35), Inches(0.36),
                text="Direct Weight Compilation", font_name=FONT_SERIF, font_size=16, bold=True, color=ACCENT)
    add_rich_bullets(
        slide, Inches(0.90), Inches(4.12), Inches(5.35), Inches(1.25),
        [
            ("No training loop:", "Constructs exact weights directly from a specification."),
            ("Immune to flat gradients:", "Solves parity, PRNGs, and exact symbolic logic easily."),
        ],
        font_size=13.5, space_after=8
    )

    add_rect(slide, Inches(6.86), Inches(3.48), Inches(5.82), Inches(2.02), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, Inches(7.11), Inches(3.66), Inches(5.35), Inches(0.36),
                text="Gradient-Based Training", font_name=FONT_SERIF, font_size=16, bold=True, color=SLATE_DARK)
    add_rich_bullets(
        slide, Inches(7.11), Inches(4.12), Inches(5.35), Inches(1.25),
        [
            ("Data-driven search:", "Excels at messy real-world distributions we can't specify by hand."),
            ("Blind to barren plateaus:", "Can fail to find tiny circuits that undeniably exist."),
        ],
        font_size=13.5, space_after=8
    )

    add_callout_box(
        slide, Inches(0.65), Inches(5.74), Inches(12.03), Inches(0.92),
        label="The Bottom Line",
        body="Expressivity is whether a weight configuration exists; learnability is whether gradient descent can reach it. Tiny transformers are far more expressive than SGD alone reveals.",
        fill_rgb=TINT_INDIGO, accent_rgb=ACCENT, body_font=FONT_SERIF, body_size=15.5, body_italic=True
    )

    set_notes(slide, [
        "In the paper this is formalized via Para vs. Lens (Categorical Deep Learning), but the plain-English intuition is the whole point.",
        "Good spot to mention that tiny compiled models can do exact algorithms in just a few thousand parameters.",
    ])


def slide_15_takeaways(prs):
    slide = add_blank_slide(prs)
    add_editorial_chrome(
        slide, 15,
        kicker="04 · Closing Takeaways",
        title="Three Practical Shifts in How We Build",
        subtitle="Treating transformers as a general parallel programming substrate—with clear eyes on the boundaries."
    )

    pillars = [
        ("01", "Pick the Right Harness Up Front",
         "Stop forcing every problem into left-to-right text generation. Match the architecture to halting loops, equilibrium solvers, streaming windows, or tool reducers.",
         "Remember: harness choice happens at training or compilation time—not as a drop-in inference wrapper."),
        ("02", "Mix Compiled & Learned Modules Carefully",
         "Exact symbolic circuits (routing, grammars, arithmetic) and learned statistical components can share the same residual bus.",
         "Remember: enforce channel isolation so LayerNorm and superposition don't clobber compiled subspaces."),
        ("03", "Separate What Exists from What SGD Finds",
         "Don't mistake a gradient-descent failure for an architectural limit. The six framings give you design patterns for both training and direct compilation.",
         "Remember: the right mental model turns mysterious transformer behavior into familiar computer science."),
    ]

    for i, (num, heading, body, caveat) in enumerate(pillars):
        x = Inches(0.65 + i * 4.10)
        add_rect(slide, x, Inches(1.88), Inches(3.83), Inches(4.02), fill_rgb=SURFACE, line_rgb=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, x, Inches(1.88), Inches(3.83), Inches(0.07), fill_rgb=ACCENT)

        add_textbox(slide, x + Inches(0.20), Inches(2.08), Inches(0.75), Inches(0.42),
                    text=num, font_name=FONT_MONO, font_size=20, bold=True, color=ACCENT)
        add_textbox(slide, x + Inches(0.20), Inches(2.56), Inches(3.43), Inches(0.68),
                    text=heading, font_name=FONT_SERIF, font_size=15, bold=True, color=INK, line_spacing=1.18)
        add_textbox(slide, x + Inches(0.20), Inches(3.32), Inches(3.43), Inches(1.48),
                    text=body, font_name=FONT_SANS, font_size=12.5, color=INK, line_spacing=1.25)

        add_rect(slide, x + Inches(0.16), Inches(4.86), Inches(3.51), Inches(0.90), fill_rgb=TINT_INDIGO, rounded=True)
        add_textbox(slide, x + Inches(0.26), Inches(4.92), Inches(3.31), Inches(0.78),
                    text=caveat, font_name=FONT_SANS, font_size=10.8, italic=True, color=ACCENT, line_spacing=1.2, valign=MSO_ANCHOR.MIDDLE)

    add_rect(slide, Inches(0.65), Inches(6.10), Inches(12.03), Inches(0.68), fill_rgb=TINT_STONE, line_rgb=BORDER, line_pt=0.7, rounded=True)
    add_textbox(slide, Inches(0.82), Inches(6.16), Inches(11.7), Inches(0.56),
                text="Selected Reading:  Weiss et al. (2021) RASP  ·  Lindner et al. (2023) Tracr  ·  "
                     "Geshkovski et al. (2023) Particle Systems  ·  Gavranović et al. (2024) Categorical Deep Learning",
                font_name=FONT_SANS, font_size=11, color=MUTED, line_spacing=1.25, valign=MSO_ANCHOR.MIDDLE)

    set_notes(slide, [
        "Wrap cleanly on the three shifts.",
        "Open for Q&A—if anyone asks about the formal category theory, you have the full paper as backup.",
    ])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    prs = new_presentation()
    builders = [
        slide_01_title,
        slide_02_motivation,
        slide_03_step_harness,
        slide_04_caveats,
        slide_05_six_framings_overview,
        slide_06_case1_cam,
        slide_07_case2_database,
        slide_08_case3_blackboard,
        slide_09_case4_fpga,
        slide_10_case5_graph,
        slide_11_case6_particles,
        slide_12_rosetta_stone,
        slide_13_theory_predictions,
        slide_14_learning_vs_compiling,
        slide_15_takeaways,
    ]
    for fn in builders:
        fn(prs)

    prs.save(OUT_PATH)
    print(f"Saved {len(prs.slides)}-slide presentation to: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
