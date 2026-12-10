def normalize_tags(tags):
    result = []
    for tag in tags:
        value = tag.strip().lower()
        if value:
            result.append(value)
    return result
