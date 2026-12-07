{# Modules whose package exports a function of the same name, such as ``sim.run``: autosummary
   finds the function, and the page documents the whole module all the same. -#}
{{ fullname | replace("virtualmodelcontrol.", "") | escape | underline }}

.. automodule:: {{ fullname }}
   :members:
