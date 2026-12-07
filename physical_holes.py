from breadboard.rectify import template_holes

def physical_holes():
    original = template_holes()
    corrected = {}

    for name, position in original.items():
        if name[0] in "abcdefghij" and name[1:].isdigit():
            row = "jihgfedcba"["abcdefghij".index(name[0])]
            column = 64 - int(name[1:])
            name = f"{row}{column}"

        corrected[name] = position

    return corrected

if __name__ == "__main__":
    old = template_holes()
    new = physical_holes()

    print("Original E12:", old["e12"])
    print("Corrected F52:", new["f52"])
    print("Original F12:", old["f12"])
    print("Corrected E52:", new["e52"])

    assert old["e12"] == new["f52"]
    assert old["f12"] == new["e52"]
    print("PASS: Labels corrected without moving coordinates")
