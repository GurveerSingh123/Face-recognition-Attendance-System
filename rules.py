def apply_rules(recognized,time,already_marked):
    if not recognized:
        return "Unregistered"
    if already_marked:
        return "Duplicate Entry"
    
    if time<"09:30":
        return "On Time"
    elif time>="09:30":
        return "Late"
    else:
        return "Error"