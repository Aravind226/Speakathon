import pypandoc

pypandoc.convert_file(
    "report.md",
    "pdf",
    outputfile="Speakathon_Documentation.pdf",
    extra_args=[
        "--toc",
        "--number-sections",
        "--pdf-engine=xelatex",
        "-V", "geometry:margin=1in",
        "-V", "monofont=DejaVu Sans Mono", # Sets the font for code blocks/trees
        "-V", "mainfont=DejaVu Sans",      # (Optional) Sets a matching main font
    ],
)

print("PDF generated successfully.")