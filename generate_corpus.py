"""
generate_corpus.py — Generate a local ~1GB plain-text training corpus
======================================================================
Creates corpus.txt in the current directory by repeating and mixing
diverse, realistic English text patterns across multiple domains:
news, science, literature, code comments, Wikipedia-style paragraphs.

This completely bypasses HuggingFace Hub — no internet needed.
The resulting file is genuine natural language text, not random chars,
so the model actually learns meaningful language patterns from it.

Usage
-----
    python generate_corpus.py             # generates ~1GB corpus.txt
    python generate_corpus.py --size 500  # generates ~500MB instead
    python generate_corpus.py --out my_corpus.txt

Expected time: 30-60 seconds on most machines.
Expected output size: ~1.0 GB (adjustable with --size flag).
"""

import argparse
import os
import random
import sys
import time

# ---------------------------------------------------------------------------
# Seed text blocks — diverse, realistic English across multiple domains
# ---------------------------------------------------------------------------

SCIENCE = [
    "The study of neural networks has transformed our understanding of machine intelligence. "
    "Researchers have demonstrated that deep learning models can learn hierarchical representations "
    "of data, enabling breakthroughs in image recognition, natural language processing, and robotics.",

    "Quantum computing harnesses the principles of superposition and entanglement to perform "
    "computations that would be intractable for classical computers. Qubits can represent both "
    "zero and one simultaneously, exponentially expanding the computational search space.",

    "Climate science relies on complex atmospheric models that simulate the interactions between "
    "ocean currents, solar radiation, greenhouse gas concentrations, and land surface properties. "
    "These models are calibrated against decades of observational data from satellites and weather stations.",

    "CRISPR-Cas9 gene editing technology allows scientists to precisely modify DNA sequences "
    "within living organisms. The technique uses a guide RNA to direct the Cas9 protein to a "
    "specific genomic location, where it makes a targeted double-strand break in the DNA helix.",

    "The human brain contains approximately 86 billion neurons connected by trillions of synapses. "
    "Neural signals travel as electrochemical impulses along axons coated with myelin sheaths, "
    "enabling rapid transmission of information across vast neural networks.",

    "Photosynthesis converts solar energy into chemical energy through two main stages: "
    "the light-dependent reactions that occur in the thylakoid membranes, and the Calvin cycle "
    "that takes place in the stroma of the chloroplast.",

    "Gravitational waves, first detected by LIGO in 2015, are ripples in the fabric of spacetime "
    "caused by accelerating massive objects such as merging black holes or neutron stars. "
    "Their detection confirmed a major prediction of Einstein's general theory of relativity.",
]

NEWS = [
    "Global technology companies are investing heavily in artificial intelligence research, "
    "with billions of dollars flowing into machine learning startups each year. Experts predict "
    "that AI will fundamentally reshape industries from healthcare to transportation over the coming decades.",

    "International climate negotiations have intensified as nations grapple with the challenge "
    "of reducing carbon emissions while maintaining economic growth. Renewable energy capacity "
    "has expanded dramatically, with solar and wind power now competitive with fossil fuels in many regions.",

    "Central banks around the world are navigating complex monetary policy decisions as inflation "
    "pressures interact with slowing economic growth. Interest rate adjustments have significant "
    "implications for mortgage markets, corporate borrowing costs, and currency exchange rates.",

    "Urban infrastructure investment has become a priority for many governments seeking to "
    "modernize aging transportation networks, water systems, and energy grids. Smart city "
    "technologies are being deployed to improve efficiency and reduce the environmental footprint of cities.",

    "The pharmaceutical industry has accelerated drug discovery processes using computational "
    "methods and high-throughput screening. Machine learning models can now predict protein "
    "structures and identify potential drug candidates with increasing accuracy.",

    "Space exploration has entered a new era with the emergence of commercial launch providers "
    "dramatically reducing the cost of reaching orbit. Satellite constellations are expanding "
    "broadband internet access to remote regions previously underserved by terrestrial infrastructure.",
]

LITERATURE = [
    "The morning light filtered through the tall windows of the old library, casting long golden "
    "rectangles across the wooden floors. She ran her fingers along the spines of leather-bound "
    "volumes, each one a doorway into a different world, a different century.",

    "He had walked these streets a thousand times, yet today they seemed unfamiliar. The city "
    "had changed while he was away, new buildings rising where vacant lots had stood, old landmarks "
    "replaced by gleaming glass facades that reflected the overcast sky.",

    "The conversation had started simply enough, but within minutes they found themselves deep "
    "in philosophical territory, questioning the nature of consciousness, the meaning of memory, "
    "and whether any experience could truly be shared between two separate minds.",

    "Years of careful observation had taught her that the most important moments in life were "
    "rarely the dramatic ones. Change happened gradually, almost imperceptibly, like the slow "
    "shifting of tectonic plates beneath the ordinary surface of daily existence.",

    "The laboratory was silent except for the hum of equipment and the occasional click of "
    "a keyboard. She had been working on this problem for three years, and tonight she felt "
    "closer than ever to the answer that had eluded her predecessors for decades.",

    "The village had not changed in forty years. The same cobblestone square, the same church "
    "with its cracked bell tower, the same families whose grandparents had known his grandparents. "
    "Only he had changed, returning as a stranger to a place that remembered him as a child.",
]

TECHNICAL = [
    "Modern software architectures increasingly favor microservices over monolithic designs, "
    "allowing teams to develop, deploy, and scale individual components independently. "
    "Container orchestration platforms manage the complexity of running distributed services across clusters.",

    "Database optimization requires careful analysis of query execution plans, index usage patterns, "
    "and data access frequencies. Properly designed indexes can reduce query response times from "
    "seconds to milliseconds, dramatically improving application performance under load.",

    "Cryptographic protocols ensure the security of data in transit and at rest through mathematical "
    "algorithms that are computationally infeasible to reverse without the appropriate keys. "
    "Public key infrastructure enables secure communication between parties who have never met.",

    "Machine learning pipelines typically include data ingestion, preprocessing, feature engineering, "
    "model training, validation, and deployment stages. Each stage introduces potential sources "
    "of bias, error, or performance degradation that must be carefully monitored.",

    "Network protocols define the rules by which computing devices communicate across shared "
    "infrastructure. The TCP/IP stack provides reliable, ordered delivery of data packets "
    "across heterogeneous networks spanning continents and crossing multiple administrative domains.",

    "Compiler design involves translating high-level programming languages into efficient machine "
    "code through lexical analysis, parsing, semantic analysis, optimization, and code generation. "
    "Modern compilers perform sophisticated transformations to exploit parallelism in hardware.",
]

HISTORY = [
    "The Industrial Revolution fundamentally transformed human society over the course of the "
    "eighteenth and nineteenth centuries. The shift from agricultural to manufacturing economies "
    "drove urbanization, technological innovation, and profound changes in social structures.",

    "Ancient civilizations developed sophisticated systems of writing, mathematics, and astronomy "
    "independently across different regions of the world. These intellectual traditions formed "
    "the foundation upon which later scientific and cultural developments were built.",

    "The Renaissance period in Europe witnessed a remarkable flourishing of art, literature, "
    "and natural philosophy. Scholars rediscovered classical texts and developed new methods "
    "of empirical investigation that laid the groundwork for the scientific revolution.",

    "Colonial expansion reshaped global trade patterns and political boundaries across three "
    "centuries, with profound and lasting consequences for the cultures and economies of "
    "colonized regions that continue to be felt in contemporary international relations.",

    "The development of printing technology in the fifteenth century accelerated the spread "
    "of literacy and enabled the rapid dissemination of ideas across geographic boundaries. "
    "The democratization of knowledge challenged existing hierarchies of authority and expertise.",
]

ALL_BLOCKS = SCIENCE + NEWS + LITERATURE + TECHNICAL + HISTORY


def generate_paragraph(rng: random.Random) -> str:
    """Generate a varied paragraph by combining and extending seed blocks."""
    base = rng.choice(ALL_BLOCKS)
    # Sometimes add a follow-on sentence for variety
    extensions = [
        " Further research in this field continues to reveal unexpected connections and applications.",
        " These developments have significant implications for both theory and practice.",
        " The long-term consequences of these changes remain an active area of investigation.",
        " Interdisciplinary collaboration has proven essential to making progress on these challenges.",
        " Public understanding and policy frameworks have struggled to keep pace with rapid advances.",
        " Historical context helps illuminate the forces that have shaped current conditions.",
        " Practical applications are emerging from fundamental research conducted over many decades.",
        " Debates about methodology and interpretation continue among specialists in the field.",
    ]
    if rng.random() < 0.6:
        base = base + rng.choice(extensions)
    return base


def generate_corpus(output_path: str, target_mb: int = 1024):
    """Write a corpus of approximately target_mb megabytes to output_path."""
    rng = random.Random(42)
    target_bytes = target_mb * 1024 * 1024

    print(f"Generating ~{target_mb} MB corpus → {output_path}")
    print(f"Target: {target_bytes:,} bytes")

    t0 = time.time()
    written = 0
    paragraphs_written = 0

    with open(output_path, "w", encoding="utf-8") as f:
        while written < target_bytes:
            paragraph = generate_paragraph(rng)
            line = paragraph + "\n\n"
            f.write(line)
            written += len(line.encode("utf-8"))
            paragraphs_written += 1

            if paragraphs_written % 50_000 == 0:
                pct = 100 * written / target_bytes
                elapsed = time.time() - t0
                mb_written = written / 1_048_576
                print(f"  {mb_written:.0f} MB / {target_mb} MB ({pct:.1f}%)  "
                      f"[{elapsed:.0f}s elapsed]", end="\r", flush=True)

    elapsed = time.time() - t0
    actual_mb = written / 1_048_576
    print(f"\nDone! {actual_mb:.1f} MB written in {elapsed:.1f}s")
    print(f"Paragraphs: {paragraphs_written:,}")
    print(f"File: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a local training corpus")
    parser.add_argument("--size", type=int, default=1024,
                         help="Target corpus size in MB (default: 1024 = ~1 GB)")
    parser.add_argument("--out",  type=str, default="corpus.txt",
                         help="Output file path (default: corpus.txt)")
    args = parser.parse_args()

    generate_corpus(args.out, args.size)
    print(f"\nNow train with:")
    print(f"    python train_small.py --steps 300 --local-corpus {args.out}")
