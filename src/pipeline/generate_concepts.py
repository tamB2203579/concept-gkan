import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Union

import numpy as np
from tqdm import tqdm

from src.config import config, DATASET_PRESETS
from src.utils.submodular_selection import submodular_concept_selection_per_class
from src.utils.data_io import read_manifest
from src.utils.llm_client import LLMClient
from src.utils.encoder import TextEncoder

MODALITY_GUIDELINES = {
    "audio": {
        "title": "AUDIO (ACOUSTIC & PROSODIC SIGNALS ONLY)",
        "description": "Observable acoustic properties of voice and speech recordings (pitch, intonation, volume, energy, tempo, rhythm, phonation quality, voice mechanics).",
        "forbidden": (
            "1. ZERO VISUAL/FACIAL/BODY CUES: Do NOT mention eyebrows, eyes, gaze, smiles, frowns, jaw, lips, head pose, or posture.\n"
            "2. ZERO LEXICAL/GRAMMAR/TEXT CUES: Do NOT mention word choice, parts of speech (verbs, nouns, adverbs, adjectives), pronouns, vocabulary, or grammar rules.\n"
            "3. Every concept MUST be a pure acoustic descriptor of sound waves and human voice delivery."
        ),
        "hints": (
            "Acoustic & Prosodic Cues:\n"
            "  - Pitch & Intonation: sharp pitch elevation, monotone flat pitch, falling terminal contour, wide melodic variance\n"
            "  - Voice Quality & Phonation: creaky vocal fry, breathy aspiration, tense glottal constriction, tremulous pitch wobble\n"
            "  - Intensity & Dynamics: explosive acoustic intensity, subdued low amplitude, abrupt volume surges, fading trailing tail\n"
            "  - Rhythm & Timing: rapid staccato delivery, prolonged response pauses, drawn-out vowel elongation, clipped speech onset"
        ),
        "default_examples": [
            "sharp pitch elevation",
            "creaky vocal fry",
            "abrupt staccato delivery",
            "prolonged response hesitation",
            "subdued low-volume monotone",
            "drawn-out vowel elongation",
            "explosive acoustic intensity",
            "tremulous pitch wobble",
        ],
    },
    "text": {
        "title": "TEXT (LEXICAL, SYNTACTIC & PRAGMATIC TRANSCRIPTS ONLY)",
        "description": "Observable linguistic and textual features in written conversation transcripts (word choice, syntax, speech acts, rhetorical devices, dialogue stance).",
        "forbidden": (
            "1. ZERO ACOUSTIC/SOUND CUES: Do NOT mention pitch, whisper, timbre, volume, loudness, vocal fry, intonation, rumble, or acoustics.\n"
            "2. ZERO VISUAL/FACIAL/BODY CUES: Do NOT mention eyebrows, eyes, gaze, smiles, frowns, jaw, lips, head pose, or posture.\n"
            "3. Every concept MUST be a pure linguistic descriptor of written dialogue, phrasing, syntax, and vocabulary."
        ),
        "hints": (
            "Lexical, Semantic & Pragmatic Cues:\n"
            "  - Speech Acts & Stance: defensive self-justification, confrontational imperatives, hedged agreement phrasing, polite softening expressions\n"
            "  - Word Choice & Polarity: extreme positive adjectives, accusatory second-person pronouns, excessive negation usage, intensifier adverbs\n"
            "  - Syntax & Discourse: fragmented clause truncation, rhetorical question construction, repetitive clause echo, sentence-final interrogative tag"
        ),
        "default_examples": [
            "confrontational imperative vocabulary",
            "defensive self-justification phrasing",
            "hesitant mid-sentence self-correction",
            "clipped monosyllabic response",
            "rhetorical question construction",
            "excessive negation usage",
            "exclamatory enthusiastic phrasing",
            "hedged agreement phrasing",
        ],
    },
    "shared": {
        "title": "SHARED (CROSS-MODAL CONVERSATIONAL STANCE & AFFECTIVE POLARITY)",
        "description": "Observable interpersonal dynamics, conversational stance, and congruent affective behaviors manifested simultaneously across spoken tone and verbal transcripts.",
        "forbidden": (
            "1. ZERO SENSOR-LEVEL ACOUSTIC METRICS: Do NOT mention Hz, decibels, formant, pitch track, or spectrogram.\n"
            "2. ZERO STRICT GRAMMAR PARSING: Do NOT mention parts of speech, pronouns, syntax trees, or punctuation.\n"
            "3. ZERO VISUAL/FACIAL/BODY CUES: Do NOT mention eyebrows, eyes, gaze, smiles, frowns, jaw, lips, head pose, or posture.\n"
            "4. Every concept MUST describe an observable cross-modal conversational stance or emotional dynamic."
        ),
        "hints": (
            "Cross-Modal Behavioral Dynamics:\n"
            "  - Conflict & Friction: aggressive confrontational escalation, hostile argumentative rebuttal, sarcastic interpersonal provocation\n"
            "  - Warmth & Rapport: enthusiastic celebratory engagement, harmonious collaborative affirmation, affectionate shared amusement\n"
            "  - Withdrawal & Vulnerability: subdued sorrowful withdrawal, helpless apologetic concession, resigned defensive hesitation\n"
            "  - Composure & Objectivity: deliberate communicative balance, cooperative task orientation, composed factual exchange"
        ),
        "default_examples": [
            "hostile confrontational stance",
            "aggressive escalation dynamic",
            "enthusiastic celebratory engagement",
            "harmonious interpersonal rapport",
            "subdued sorrowful withdrawal",
            "resigned defensive vulnerability",
            "deliberate communicative balance",
            "calm cooperative interaction",
        ],
    },
}

FORBIDDEN_MODALITY_TERMS = {
    "shared": {
        "eyebrow", "eyebrows", "gaze", "head tilt", "nod", "nodding", "smile", "smiling",
        "frown", "frowning", "posture", "shoulder", "shoulders", "jaw clench", "lip compression",
        "eye aperture", "facial", "face", "gesture", "gestures",
    },
    "audio": {
        "eyebrow", "eyebrows", "gaze", "head tilt", "nod", "nodding", "smile", "smiling",
        "frown", "frowning", "posture", "shoulder", "shoulders", "jaw clench", "lip compression",
        "eye aperture", "facial", "face", "gesture", "gestures",
        "clause", "sentence", "adverb", "adjective", "pronoun", "negation", "imperative verb", "syntax",
    },
    "text": {
        "pitch", "timbre", "whisper", "whispered", "whispering", "volume", "rumble", "frequency",
        "acoustic", "loudness", "vocal fry", "intonation", "glissando", "falsetto", "decibel", "hz",
        "amplitude", "resonance", "jitter", "shimmer", "monotone", "staccato", "vocal", "voice quality",
        "eyebrow", "eyebrows", "gaze", "head tilt", "nod", "nodding", "smile", "smiling",
        "frown", "frowning", "posture", "shoulder", "shoulders", "jaw clench", "lip compression",
        "eye aperture", "facial", "face", "gesture", "gestures",
    },
}

USER_PROMPT_TEMPLATE = """You are building a high-quality, interpretable concept pool for a Concept Bottleneck Model (CBM).
TASK: Generate {n} distinct, high-quality descriptive concepts strictly for the [{modality_upper}] modality in {dataset_name}.
Dataset context: {dataset_detail}.

Target Emotion Discrimination Space: {emotion_list}.
Each concept must represent a concrete, physically observable [{modality_upper}] cue providing discriminative evidence to differentiate between these target states.

Modality Focus Areas for [{modality_upper}]:
{modality_hints}

Exemplary [{modality_upper}] Concepts (Notice all are 100% pure {modality_upper}):
{examples}

STRICT MODALITY BOUNDARIES & PROHIBITIONS FOR [{modality_upper}]:
{modality_forbidden}

Strict Generation Rules:
1. Modality Purity: Every single concept MUST be strictly observable in the {modality_upper} signal. Zero cross-modal leakage!
2. Concept Format: Short, atomic noun/adjective phrases (no longer than {max_words} words per concept, lowercase preferred).
3. Zero Emotion Leakage: DO NOT use explicit emotion names or synonyms (e.g. ban 'angry', 'anger', 'happy', 'happiness', 'sad', 'sadness', 'joy', 'fear', 'neutral', 'disgust', 'surprise', 'depressed', 'furious').
4. No Vague Judgments: Avoid subjective mental states (e.g. avoid 'bad mood', 'friendly vibe', 'feels upset').
5. Novelty: Do NOT duplicate or rephrase any already generated concepts listed below:
{existing}

Output Requirements:
- Return EXACTLY {n} concepts.
- Exactly one concept per line.
- Do NOT include numbers, bullet points, asterisks, categories, or explanatory commentary.

Return only the concept lines:"""


CLASS_USER_PROMPT_TEMPLATE = """You are building a high-quality, interpretable concept pool for a Concept Bottleneck Model (CBM).
TASK: Generate {n} distinct, high-quality descriptive candidate concepts strictly for the [{modality_upper}] modality that are characteristic and discriminative for the emotion target '{target_emotion}' in {dataset_name}.
Dataset context: {dataset_detail}.

Target Emotion Focus: '{target_emotion}' (contrast against other states: {emotion_list}).
Each concept must represent a concrete, physically observable [{modality_upper}] cue providing strong discriminative evidence for '{target_emotion}'.

Modality Focus Areas for [{modality_upper}]:
{modality_hints}

Exemplary [{modality_upper}] Concepts (Notice all are 100% pure {modality_upper}):
{examples}

STRICT MODALITY BOUNDARIES & PROHIBITIONS FOR [{modality_upper}]:
{modality_forbidden}

Strict Generation Rules:
1. Modality Purity: Every single concept MUST be strictly observable in the {modality_upper} signal. Zero cross-modal leakage!
2. Concept Format: Short, atomic noun/adjective phrases (no longer than {max_words} words per concept, lowercase preferred).
3. Zero Emotion Leakage: DO NOT use explicit emotion names or synonyms (e.g. ban 'angry', 'anger', 'happy', 'happiness', 'sad', 'sadness', 'joy', 'fear', 'neutral', 'disgust', 'surprise', 'depressed', 'furious').
4. No Vague Judgments: Avoid subjective mental states (e.g. avoid 'bad mood', 'friendly vibe', 'feels upset').
5. Novelty: Do NOT duplicate or rephrase any already generated concepts listed below:
{existing}

Output Requirements:
- Return EXACTLY {n} concepts.
- Exactly one concept per line.
- Do NOT include numbers, bullet points, asterisks, categories, or explanatory commentary.

Return only the concept lines:"""


EMOTION_TERMS = {
    "emotion", "emotional", "emotionally", "emotive", "emotively",
    "feeling", "feelings",
    "ang", "anger", "angry", "angrily", "furious", "fury", "irritated", "irritation",
    "hap", "happy", "happiness", "joy", "joyful", "cheerful", "ecstatic",
    "sad", "sadness", "sadly", "sorrow", "sorrowful", "depressed", "depression", "gloomy", "melancholy",
    "neu", "neutral", "neutrally",
    "fear", "fearful", "afraid", "scared", "terrified", "terror", "anxious", "anxiety", "panic",
    "disgust", "disgusted", "disgusting", "revulsion",
    "surprise", "surprised", "surprising", "astonished", "shocked",
}


class ConceptFilter:
    """Hard filter enforcing emotion-leakage, modality-purity, and length constraints."""

    def __init__(
        self,
        emotion_classes: Optional[List[str]] = None,
        forbidden_modality_terms: Optional[Dict[str, Set[str]]] = None,
    ):
        self.emotion_classes: List[str] = [str(c) for c in (emotion_classes or [])]
        self.forbidden_modality_terms = (
            forbidden_modality_terms if forbidden_modality_terms is not None else FORBIDDEN_MODALITY_TERMS
        )
        self._emotion_terms: Optional[Set[str]] = None

    @staticmethod
    def normalise_terms(terms: List[str]) -> Set[str]:
        """Normalize labels into token phrases used by the hard concept filter."""
        normalized: Set[str] = set()
        for term in terms:
            value = re.sub(r"[^\w]+", " ", str(term).casefold(), flags=re.UNICODE).strip()
            if value:
                normalized.add(value)
        return normalized

    def expand_emotion_terms(self) -> Set[str]:
        """Build a conservative vocabulary of emotion labels and inflections."""
        if self._emotion_terms is not None:
            return self._emotion_terms

        terms = set(EMOTION_TERMS)
        terms.update(label.casefold().strip() for label in self.emotion_classes if label.strip())

        for label in list(terms):
            if label.endswith("ness") and len(label) > 5:
                terms.add(label[:-4])
            if label.endswith("ful") and len(label) > 4:
                terms.add(label[:-3])
            if label.endswith("ly") and len(label) > 4:
                terms.add(label[:-2])
            if label.endswith("ed") and len(label) > 4:
                terms.add(label[:-2])
            if label.endswith("ing") and len(label) > 5:
                terms.add(label[:-3])

        self._emotion_terms = self.normalise_terms(sorted(terms))
        return self._emotion_terms

    def contains_emotion_term(self, text: str) -> bool:
        """Return true when a concept contains a class name or its variant."""
        tokens = re.sub(r"[^\w]+", " ", str(text).casefold(), flags=re.UNICODE).split()
        if not tokens:
            return False
        for term in self.expand_emotion_terms():
            term_tokens = term.split()
            width = len(term_tokens)
            if width == 1 and term_tokens[0] in tokens:
                return True
            for start in range(len(tokens) - width + 1):
                if tokens[start:start + width] == term_tokens:
                    return True
        return False

    def violates_modality_boundary(self, concept: str, modality: str) -> bool:
        """Return true when a concept contains terms strictly forbidden for that modality."""
        tokens = set(re.sub(r"[^\w]+", " ", str(concept).casefold(), flags=re.UNICODE).split())
        text_folded = str(concept).casefold()
        for forbidden in self.forbidden_modality_terms.get(modality, set()):
            if " " in forbidden:
                if forbidden in text_folded:
                    return True
            else:
                if forbidden in tokens:
                    return True
        return False

    @staticmethod
    def length_ok(concept: str, max_words: int) -> bool:
        return len(concept.split()) <= max_words


class ConceptPromptBuilder:
    """Builds modality-pure system/user prompts and parses raw LLM concept output."""

    def __init__(
        self,
        guidelines: Optional[Dict[str, Dict]] = None,
        class_template: str = CLASS_USER_PROMPT_TEMPLATE,
        prompt_template: str = USER_PROMPT_TEMPLATE,
    ):
        self.guidelines = guidelines if guidelines is not None else MODALITY_GUIDELINES
        self.class_template = class_template
        self.prompt_template = prompt_template

    def guidelines_for(self, modality: str) -> Dict:
        return self.guidelines.get(modality, {})

    def default_examples(self, modality: str) -> List[str]:
        return self.guidelines_for(modality).get("default_examples", [])

    def system_prompt(self, modality: str) -> str:
        mod_info = self.guidelines_for(modality)
        mod_title = mod_info.get("title", f"{modality.upper()} ONLY")
        return (
            f"You are a leading scientist in affective computing specializing strictly in {mod_title}. "
            f"Your goal is to extract human-interpretable, physically observable behavioral concepts "
            f"for Concept Bottleneck Models (CBMs) specifically and exclusively for the {modality.upper()} modality. "
            "You define fine-grained, objective descriptors without relying on subjective emotion labels or leaking cues from other modalities."
        )

    def build_class_prompt(
        self,
        modality: str,
        target_emotion: str,
        n: int,
        max_words: int,
        existing: str,
        dataset_name: str,
        dataset_detail: str,
        emotion_list: str,
        examples: List[str],
    ) -> str:
        mod_guide = self.guidelines_for(modality)
        return self.class_template.format(
            n=n,
            max_words=max_words,
            existing=existing,
            modality_upper=modality.upper(),
            target_emotion=target_emotion,
            dataset_name=dataset_name,
            dataset_detail=dataset_detail,
            emotion_list=emotion_list,
            modality_hints=mod_guide.get("hints", f"{modality} cues relevant to emotion recognition"),
            modality_forbidden=mod_guide.get("forbidden", "Stay within the target modality."),
            examples="\n".join(f"- {e}" for e in examples),
        )

    @staticmethod
    def parse_concepts(text: str) -> List[str]:
        out: List[str] = []
        for raw in text.splitlines():
            line = raw.strip().strip("-*").strip()
            line = re.sub(r"^\d+[\.\)]\s*", "", line)
            line = line.strip('"').strip()
            if not line:
                continue
            out.append(line)
        return out


class ConceptGenerator:
    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        encoder: Optional[TextEncoder] = None,
        output_dir: Optional[Path] = None,
        text_manifest: Optional[Path] = None,
        temperature: Optional[float] = None,
        prompt_builder: Optional[ConceptPromptBuilder] = None,
    ):
        self.llm = llm or LLMClient(temperature=temperature)
        self.encoder = encoder or TextEncoder()
        self.output_dir = Path(output_dir) if output_dir is not None else config.CONCEPTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.text_manifest = Path(text_manifest) if text_manifest is not None else config.TEXT_MANIFEST
        self.prompt_builder = prompt_builder or ConceptPromptBuilder()

        self._dataset_embeddings: Optional[np.ndarray] = None
        self._dataset_labels: Optional[List[int]] = None

    def _load_dataset(
        self,
        emotion_classes: Optional[List[str]] = None,
        show_progress_bar: bool = True,
    ) -> None:
        if self._dataset_embeddings is not None and self._dataset_labels is not None:
            return
        rows = read_manifest(self.text_manifest)
        if not rows:
            raise SystemExit(f"No transcripts found in {self.text_manifest}")

        if emotion_classes:
            emotion_map = {e.lower(): i for i, e in enumerate(emotion_classes)}
        else:
            preset = DATASET_PRESETS.get(config.DATASET_NAME, DATASET_PRESETS["iemocap"])
            emotion_map = preset["emotion_map"]

        transcripts = []
        labels = []
        for r in rows:
            t = (r.get("transcript", "") or "").strip()
            e = str(r.get("emotion", "") or "").strip().lower()
            if t and e in emotion_map:
                transcripts.append(t)
                labels.append(emotion_map[e])

        if not transcripts:
            transcripts = [r.get("transcript", "") or "" for r in rows if (r.get("transcript", "") or "").strip()]
            labels = [0] * len(transcripts)

        self._dataset_labels = labels
        self._dataset_embeddings = self.encoder.encode_sentences(
            transcripts,
            batch_size=128,
            show_progress_bar=show_progress_bar,
        )

    def _resolve_modality_order(self, modalities: Optional[List[str]]) -> List[str]:
        raw_mods = set(modalities) if modalities else {"audio", "text"}
        is_multimodal = len(raw_mods.intersection({"audio", "text"})) >= 2

        modality_order: List[str] = []
        if is_multimodal:
            modality_order = ["audio", "text"]
        else:
            for m in ["audio", "text"]:
                if m in raw_mods:
                    modality_order.append(m)
            if not modality_order:
                modality_order = list(modalities) if modalities else ["audio", "text"]
        return modality_order

    def _distribute_targets(self, target_count: int, modality_order: List[str]) -> Dict[str, int]:
        num_mods = len(modality_order)
        base_target = target_count // num_mods
        remainder = target_count % num_mods
        return {
            m: base_target + (1 if idx < remainder else 0)
            for idx, m in enumerate(modality_order)
        }

    def _examples_for(self, modality: str, examples: Optional[Union[Dict[str, List[str]], List[str]]]) -> List[str]:
        mod_guide = self.prompt_builder.guidelines_for(modality)
        if isinstance(examples, dict):
            return examples.get(modality, mod_guide.get("default_examples", []))
        if isinstance(examples, list) and examples:
            return examples
        return mod_guide.get("default_examples", [])

    def _balance_selection(
        self,
        selected_concepts: List[str],
        class_candidates: Dict[str, List[str]],
        emotion_classes: List[str],
        mod_target: int,
        k_class: int,
    ) -> List[str]:
        if len(selected_concepts) > mod_target:
            # Round-robin selection across classes to preserve class balance
            class_selected = {emotion: [] for emotion in emotion_classes}
            for c in selected_concepts:
                for emotion in emotion_classes:
                    if c in class_candidates.get(emotion, []):
                        class_selected[emotion].append(c)
                        break
            balanced = []
            for idx in range(k_class):
                for emotion in emotion_classes:
                    if idx < len(class_selected[emotion]) and len(balanced) < mod_target:
                        balanced.append(class_selected[emotion][idx])
            return balanced if len(balanced) == mod_target else selected_concepts[:mod_target]

        if len(selected_concepts) < mod_target:
            for emotion in emotion_classes:
                if len(selected_concepts) >= mod_target:
                    break
                for c in class_candidates.get(emotion, []):
                    if c not in selected_concepts:
                        selected_concepts.append(c)
                        if len(selected_concepts) >= mod_target:
                            break
        return selected_concepts

    def generate(
        self,
        target_count: int = 0,
        max_words: int = 0,
        per_call: int = 0,
        max_calls: int = 0,
        submodular_alpha: Optional[float] = None,
        submodular_beta: Optional[float] = None,
        submodular_k_per_class: Optional[int] = None,
        show_progress_bar: bool = True,
        emotion_classes: Optional[List[str]] = None,
        dataset_name: str = "iemocap",
        dataset_description: Optional[str] = None,
        dataset_detail: Optional[str] = None,
        examples: Optional[Union[Dict[str, List[str]], List[str]]] = None,
        modalities: Optional[List[str]] = None,
    ) -> Dict:
        target_count = target_count or config.CONCEPT_TARGET_COUNT
        max_words = max_words or config.CONCEPT_MAX_WORDS
        per_call = per_call or config.CONCEPT_PER_CALL
        max_calls = max_calls or config.CONCEPT_MAX_CALLS
        submodular_alpha = config.CONCEPT_SUBMODULAR_ALPHA if submodular_alpha is None else submodular_alpha
        submodular_beta = config.CONCEPT_SUBMODULAR_BETA if submodular_beta is None else submodular_beta
        submodular_k = config.CONCEPT_SUBMODULAR_K_PER_CLASS if submodular_k_per_class is None else submodular_k_per_class

        preset = DATASET_PRESETS.get(dataset_name, DATASET_PRESETS["iemocap"])
        if emotion_classes is None:
            emotion_classes = preset["emotion_names"]
        if dataset_description is None:
            dataset_description = preset["dataset_description"]
        if dataset_detail is None:
            dataset_detail = preset["dataset_detail"]
        if examples is None:
            examples = preset["concept_examples"]
        if modalities is None:
            modalities = preset["modalities"]

        self._load_dataset(emotion_classes=emotion_classes, show_progress_bar=show_progress_bar)

        concept_filter = ConceptFilter(emotion_classes)
        modality_order = self._resolve_modality_order(modalities)
        num_mods = len(modality_order)
        mod_targets = self._distribute_targets(target_count, modality_order)

        accepted_by_mod: Dict[str, List[str]] = {m: [] for m in modality_order}
        original: List[str] = []
        seen: Set[str] = set()
        stats = {
            "generated": 0, "rejected_emotion": 0, "rejected_modality": 0, "rejected_length": 0, "duplicate": 0
        }

        calls_per_mod = max(1, max_calls // num_mods)

        for mod in modality_order:
            mod_target = mod_targets[mod]
            mod_system_prompt = self.prompt_builder.system_prompt(mod)
            mod_examples = self._examples_for(mod, examples)

            class_candidates: Dict[str, List[str]] = {emotion: [] for emotion in emotion_classes}
            mod_all_candidates: List[str] = []

            # Number of candidate generation passes per emotion class
            calls_per_class = max(1, calls_per_mod // len(emotion_classes))
            total_tasks = [(emotion, call_i) for emotion in emotion_classes for call_i in range(calls_per_class)]

            iterator = total_tasks
            if show_progress_bar:
                iterator = tqdm(total_tasks, desc=f"generate-{mod}-candidates", unit="call")

            for emotion, _ in iterator:
                existing_list = class_candidates[emotion][-10:] + [
                    c for other_m in modality_order if other_m != mod for c in accepted_by_mod[other_m][-5:]
                ]
                existing = "\n".join(f"- {c}" for c in existing_list) or "(none yet)"
                prompt = self.prompt_builder.build_class_prompt(
                    modality=mod,
                    target_emotion=emotion,
                    n=per_call,
                    max_words=max_words,
                    existing=existing,
                    dataset_name=dataset_description,
                    dataset_detail=dataset_detail,
                    emotion_list=", ".join(emotion_classes),
                    examples=mod_examples,
                )
                raw = self.llm.generate(prompt, system_prompt=mod_system_prompt)
                candidates = self.prompt_builder.parse_concepts(raw)

                filtered_candidates = []
                for candidate in candidates:
                    if concept_filter.contains_emotion_term(candidate):
                        stats["rejected_emotion"] += 1
                    elif concept_filter.violates_modality_boundary(candidate, mod):
                        stats["rejected_modality"] += 1
                    elif not concept_filter.length_ok(candidate, max_words):
                        stats["rejected_length"] += 1
                    else:
                        filtered_candidates.append(candidate)

                new_candidates = [c for c in filtered_candidates if c.lower() not in seen]
                for c in filtered_candidates:
                    if c.lower() in seen:
                        stats["duplicate"] += 1
                seen.update(c.lower() for c in new_candidates)
                original.extend(new_candidates)
                stats["generated"] += len(filtered_candidates)

                class_candidates[emotion].extend(new_candidates)
                mod_all_candidates.extend(new_candidates)

            # Perform Submodular Selection
            if mod_all_candidates:
                # Encode unique candidates for this modality
                unique_cands = list(dict.fromkeys(mod_all_candidates))
                cand_embs = self.encoder.encode_sentences(unique_cands, show_progress_bar=False)
                emb_map = {c: cand_embs[i] for i, c in enumerate(unique_cands)}

                # Calculate k per class to fulfill mod_target balanced across all classes
                n_classes = len(emotion_classes)
                k_class = max(1, submodular_k, int(np.ceil(mod_target / n_classes)))

                selected_concepts = submodular_concept_selection_per_class(
                    class_to_candidates=class_candidates,
                    concept_embeddings_map=emb_map,
                    sample_embeddings=self._dataset_embeddings,
                    class_labels=self._dataset_labels,
                    emotion_classes=emotion_classes,
                    k_per_class=k_class,
                    alpha=submodular_alpha,
                    beta=submodular_beta,
                )
                # Ensure all classes are represented and exactly mod_target concepts are returned
                selected_concepts = self._balance_selection(
                    selected_concepts=selected_concepts,
                    class_candidates=class_candidates,
                    emotion_classes=emotion_classes,
                    mod_target=mod_target,
                    k_class=k_class,
                )
                accepted_by_mod[mod] = selected_concepts
            else:
                accepted_by_mod[mod] = []

        accepted_audio = accepted_by_mod.get("audio", [])
        accepted_text = accepted_by_mod.get("text", [])
        accepted_combined = []
        for m in modality_order:
            accepted_combined.extend(accepted_by_mod[m])

        self.save(
            concepts=accepted_combined,
            audio_concepts=accepted_audio,
            text_concepts=accepted_text,
            dataset_name=dataset_name,
        )
        stats["accepted"] = len(accepted_combined)
        stats["accepted_audio"] = len(accepted_audio)
        stats["accepted_text"] = len(accepted_text)
        stats["generated_candidates"] = len(original)
        return stats

    def save(
        self,
        concepts: List[str],
        audio_concepts: Optional[List[str]] = None,
        text_concepts: Optional[List[str]] = None,
        original: Optional[List[str]] = None,
        shared_concepts: Optional[List[str]] = None,
        dataset_name: Optional[str] = None,
    ) -> None:
        audio_concepts = audio_concepts if audio_concepts is not None else []
        text_concepts = text_concepts if text_concepts is not None else []

        prefix = f"{dataset_name}_" if dataset_name else ""

        json_path = self.output_dir / f"{prefix}concepts_filtered.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(concepts, f, indent=2, ensure_ascii=False)

        audio_path = self.output_dir / f"{prefix}concepts_filtered_audio.json"
        with audio_path.open("w", encoding="utf-8") as f:
            json.dump(audio_concepts, f, indent=2, ensure_ascii=False)

        text_path = self.output_dir / f"{prefix}concepts_filtered_text.json"
        with text_path.open("w", encoding="utf-8") as f:
            json.dump(text_concepts, f, indent=2, ensure_ascii=False)

        print(f"[ok] accepted {len(concepts)} concepts (audio + text) -> {json_path}")
        print(f"[ok] audio {len(audio_concepts)} concepts -> {audio_path}")
        print(f"[ok] text {len(text_concepts)} concepts -> {text_path}")


class ConceptGenerationPipeline:
    """High-level orchestrator wiring an encoder/LLM into a :class:`ConceptGenerator`."""

    def __init__(
        self,
        encoder: Optional[TextEncoder] = None,
        llm: Optional[LLMClient] = None,
        output_dir: Optional[Path] = None,
        text_manifest: Optional[Path] = None,
        temperature: Optional[float] = None,
        device: Optional[str] = None,
        prompt_builder: Optional[ConceptPromptBuilder] = None,
    ):
        if encoder is None:
            encoder = TextEncoder(device=device)
        self.generator = ConceptGenerator(
            llm=llm,
            encoder=encoder,
            output_dir=output_dir,
            text_manifest=text_manifest,
            temperature=temperature,
            prompt_builder=prompt_builder,
        )

    def run(self, **kwargs) -> Dict:
        return self.generator.generate(**kwargs)


def run(
    output_dir: Optional[Path] = None,
    text_manifest: Optional[Path] = None,
    target_count: Optional[int] = None,
    max_words: Optional[int] = None,
    per_call: Optional[int] = None,
    max_calls: Optional[int] = None,
    submodular_alpha: Optional[float] = None,
    submodular_beta: Optional[float] = None,
    submodular_k_per_class: Optional[int] = None,
    device: Optional[str] = None,
    show_progress_bar: bool = True,
    emotion_classes: Optional[List[str]] = None,
    dataset_name: str = "iemocap",
    modalities: Optional[List[str]] = None,
    temperature: Optional[float] = None,
) -> Dict:
    pipeline = ConceptGenerationPipeline(
        output_dir=output_dir,
        text_manifest=text_manifest,
        temperature=temperature,
        device=device,
    )
    return pipeline.run(
        target_count=target_count or 0,
        max_words=max_words or 0,
        per_call=per_call or 0,
        max_calls=max_calls or 0,
        submodular_alpha=submodular_alpha,
        submodular_beta=submodular_beta,
        submodular_k_per_class=submodular_k_per_class,
        show_progress_bar=show_progress_bar,
        emotion_classes=emotion_classes,
        dataset_name=dataset_name,
        modalities=modalities,
    )
