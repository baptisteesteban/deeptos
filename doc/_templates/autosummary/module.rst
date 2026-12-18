{{ fullname | escape | underline }}

{% if fullname == "deeptos" %}
.. automodule:: {{ fullname }}
   :members:
   :imported-members:
{% else %}
.. automodule:: {{ fullname }}
   :members:
   :imported-members:
{% endif %}
