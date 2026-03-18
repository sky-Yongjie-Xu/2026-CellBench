from inspect import isclass
from pkgutil import iter_modules
from pathlib import Path
from importlib import import_module


package_dir = Path(__file__).resolve().parent
module_name_list = ['Tradition', 'CellPLM', 'Geneformer', 'LangCell', 'scFoundation', 'scGPT', 'scMulan', 'Nicheformer', 'Tabula']

for module_name in module_name_list:
    module = import_module(f"{__name__}.{module_name}")
    for attribute_name in dir(module):
        attribute = getattr(module, attribute_name)

        if isclass(attribute):
            globals()[attribute_name] = attribute