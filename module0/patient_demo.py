class Patient:
    def __init__(self, name, age):
        self.name = name
        self.age = age

    def greet(self):
        return f"Hello, {self.name}"

p1 = Patient("Raman", 30)
p2 = Patient("tarun", 24)

print(p1.greet())
print(p2.greet())
