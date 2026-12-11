Build the current 9-page article from `paper/` with a TeX Live installation:

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The reviewed compiled article is `final_submission/main.pdf`. The local draft
supplement and its licensed imagery plates are excluded from publication.
