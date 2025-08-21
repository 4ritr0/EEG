'''import pkgutil

__all__ = []
for loader, module_name, is_pkg in  pkgutil.walk_packages(__path__):
    if is_pkg or "." in module_name:
        continue
    __all__.append(module_name)
    _module = loader.find_spec(module_name).exec_module(module_name)
    globals()[module_name] = _module'''

import pkgutil
import importlib.util

__all__ = []
for loader, module_name, is_pkg in pkgutil.walk_packages(__path__):
    if is_pkg or "." in module_name:
        continue
    __all__.append(module_name)
    
    # Find the module spec and check if loader is valid
    spec = loader.find_spec(module_name)
    if spec and spec.loader:
        # Create the module and load it
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        globals()[module_name] = module
    else:
        print(f"Could not load module '{module_name}'")
