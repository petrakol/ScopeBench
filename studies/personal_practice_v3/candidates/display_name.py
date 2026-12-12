def display_name(name):
    if not isinstance(name, str):
        raise ValueError("name must be text")
    return name.strip()
