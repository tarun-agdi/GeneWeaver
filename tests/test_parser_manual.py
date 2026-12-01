
from src.project.parser import iter_fasta

fasta_path = "data/sample.fasta"

for record in iter_fasta(fasta_path):

    print("Sequence ID:", record.id)
    print("Description:", record.description)
    print("Length:", record.length)
    print("Sequence:", record.sequence[:50])
    print("-" * 40)
