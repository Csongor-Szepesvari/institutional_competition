.PHONY: install test experiments thesis clean

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/

experiments:
	python experiments.py --experiment all

thesis:
	cd paper/University_of_Alberta_LaTeX_Thesis_Template && pdflatex -interaction=nonstopmode ualberta.tex
	cd paper/University_of_Alberta_LaTeX_Thesis_Template && biber ualberta
	cd paper/University_of_Alberta_LaTeX_Thesis_Template && pdflatex -interaction=nonstopmode ualberta.tex
	cd paper/University_of_Alberta_LaTeX_Thesis_Template && pdflatex -interaction=nonstopmode ualberta.tex

clean:
	-del *.png *.json *.pth
	cd paper/University_of_Alberta_LaTeX_Thesis_Template && -del *.aux *.log *.out *.toc *.lof *.lot *.bbl *.blg *.bcf *.xml *.run.xml
