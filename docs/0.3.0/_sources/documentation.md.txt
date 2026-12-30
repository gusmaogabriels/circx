# Building and editing this documentation

The chapter sources are MyST Markdown. Equations are editable LaTeX, not
screenshots. Sphinx and MathJax render inline mathematics, numbered display
equations and mathematical labels in the coupling figure.

Install the documentation dependencies in a separate environment, then build:

```sh
python -m pip install -r docs/requirements.txt
python -m sphinx -n -W --keep-going -b html docs/source build/docs
```

Open `build/docs/index.html`. Read the Docs uses the same source tree through
the repository's `.readthedocs.yaml`. Connecting the repository to that service
is a separate publication step. The configuration alone does not publish it.

The documentation build does not import circx/JAX or execute reactor solves.
Run numerical examples with the package and its test dependencies installed.

## Mathematical source

Use `$...$` for inline mathematics. For a numbered equation:

````md
```{math}
:label: eq-example-balance
\frac{d\mathbf n}{dt}=\mathbf M\mathbf R
```

Refer to it with {eq}`eq-example-balance`.
````

Keep units, phase conventions and assumptions beside each equation. A
state-dependent conversion or storage volume needs its product-rule terms.
Do not apply a per-site rate conversion to a homogeneous gas reaction.

The HTML coupling figure keeps its LaTeX in `.math` elements inside SVG
`foreignObject` labels. Solid lines denote mathematical dependence and dashed
lines denote state evolution. Give the figure a textual description so it also
remains understandable without its visual layout.

MathJax 3.2.2 is loaded from its pinned CDN URL. This Read the Docs build needs
network access to render mathematics in the browser.


## Documentation organization

The landing page introduces the general numerical problem before application
vocabulary. Start-here pages use a non-chemical example. Numerical-concept pages
define ODEs, roots, DAEs, constraints, structural reduction and derivatives.
Kinetics/reactor chapters retain the detailed stoichiometric and transport
formulations. Interface and agent pages distinguish current contracts from
proposals. Verification pages state the measured scope of each example.

Keep API reference adjacent to runnable examples and explicit capability
limits. Add new application chapters without making their terminology a
requirement of the general problem layer.
