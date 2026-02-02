import os
import ast
import json
import pandas as pd
from openai import OpenAI
import openai

# ===================== CONFIG =====================

DESKTOP = "/Users/kyungphillee/Desktop" # change predir as needed

# 1) video summaries
VIDEO_SUMMARY_OUTPUT = os.path.join(DESKTOP, "video_summary.csv")
VIDEO_FILES = [
    os.path.join(DESKTOP, "videos_output", "video_summary_YT_10_Ad.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_TT_YT_Ad.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_TT_5_Ad.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_YT_5_Ad.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_TT_10_Ad.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_YT_10_Vid.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_TT_10_Vid.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_YT_5_Vid.csv"),
    os.path.join(DESKTOP, "videos_output", "video_summary_TT_5_Vid.csv"),
    # keep adding VIDEO FILEs here as needed
]

# 2) Qualtrics raw + intermediates
QUALTRICS_RAW = os.path.join(
    DESKTOP,
    "attention-main-launch-additional_November 21, 2025_19.27.csv", # changeas needed
)
ATTENTION_CLEAN = os.path.join(DESKTOP, "attention-main-launch-additional.csv")
ATTENTION_MERGED_COLS = os.path.join(
    DESKTOP, "attention-main-launch-additional_cleaned.csv"
)
MERGED_WITH_VIDEO = os.path.join(
    DESKTOP, "attention-main-launch-additional_merged.csv"
)
FINAL_OUTPUT = os.path.join(
    DESKTOP, "attention-main-launch-additional_final.csv"
)

# 3) OpenAI config
openai.api_key = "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"
client = OpenAI(api_key=openai.api_key)
LLM_MODEL = "gpt-4.1-mini"

# ===================== HELPERS =====================

def s(val):
    """Safe string: NaN -> '' and strip spaces."""
    if pd.isna(val):
        return ""
    return str(val).strip()


def safe_list(val):
    """Parse a string like "['A', 'B']" into a Python list; return [] on failure."""
    txt = s(val)
    if not txt:
        return []
    try:
        return ast.literal_eval(txt)
    except Exception:
        return []


def last_item(val):
    lst = safe_list(val)
    return lst[-1] if lst else ""


def merge_columns(df: pd.DataFrame, cols, new_name: str) -> pd.DataFrame:
    """Backfill across given cols into new_name, then drop the sources if present."""
    existing = [c for c in cols if c in df.columns]
    if existing:
        df[new_name] = df[existing].bfill(axis=1).iloc[:, 0]
        df.drop(columns=existing, inplace=True)
    else:
        df[new_name] = pd.NA
    return df


def call_openai_ad(survey_response, correct_list, pid):
    print(f"[API] AD match called for PID={pid}")
    print(f"       survey_response = {survey_response}")
    print(f"       correct_list    = {correct_list}")

    system_prompt = """
You are a strict classification assistant.

Your job:
- Decide how a single survey_response relates to a list of ground-truth ads (correct_response_list).
- Then return a JSON object with fields:
    "match": 0, 1, or 2
    "analysis": a string (either "" or a 1-based index)

Definitions:
- survey_response: a free-text answer from a participant about which ad they remember.
- correct_response_list: an ordered list of ad labels (strings). The LAST element is the "last ad".

NORMALIZATION RULES (when comparing):
- Ignore case (case-insensitive).
- Ignore leading/trailing spaces.
- Ignore trivial punctuation differences.
- Minor spelling differences, pluralization, or obvious synonyms should still count as a concept match.
- Treat very short functional words ("the", "a", "an") as irrelevant for matching.

MATCH RULES:
1) If survey_response is empty, blank, or just whitespace:
   - Set match = 0
   - Set analysis = ""

2) Otherwise, find which element(s) of correct_response_list it conceptually matches.

3) If it clearly matches ONLY the LAST element of correct_response_list:
   - Set match = 2
   - Set analysis = ""

4) If it matches one or more NON-LAST elements, but does NOT clearly match the LAST element:
   - Set match = 1
   - Set analysis = the 1-based index (as a string) of ONE matched non-last element.
   - If multiple non-last matches exist, pick the earliest (smallest index).

5) If it does not clearly match ANY element:
   - Set match = 0
   - Set analysis = "".

OUTPUT FORMAT:
- Output MUST be a single JSON object, e.g. {"match": 2, "analysis": ""}.
- No backticks, no code fences, no extra keys or explanation.
""".strip()

    user_prompt = f"""
survey_response: {survey_response}
correct_response_list: {correct_list}
""".strip()

    msg = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )

    raw = msg.choices[0].message.content.strip()
    print(f"[API RESPONSE PID={pid}] {raw}")

    try:
        data = json.loads(raw)
        match = int(data.get("match", 0))
        analysis = str(data.get("analysis", "")).strip()
    except Exception:
        print("[WARN] Failed to parse GPT JSON output, defaulting to match=0, analysis='' ")
        match = 0
        analysis = ""
    return match, analysis


def call_openai_video(survey_response, correct_response, pid):
    """Video arms: decide if survey_response matches the (single) correct_response. Return match ∈ {0,2}."""
    print(f"[API] VIDEO match called for PID={pid}")
    print(f"       survey_response = {survey_response}")
    print(f"       correct_response = {correct_response}")

    system_prompt = """
You are a strict binary classifier.

Your job:
- Compare a single survey_response with a single correct_response.
- Decide if they conceptually match or not.
- Return ONLY one integer: 2 or 0.

NORMALIZATION RULES:
- Ignore case and surrounding spaces.
- Ignore trivial punctuation.
- Minor spelling differences, pluralization, or obvious synonyms can still count as a concept match.
- If survey_response clearly refers to the same creator/topic/content as correct_response, treat as a match.

MATCH RULES:
1) If survey_response is empty, blank, or only whitespace: return 0.
2) If survey_response conceptually matches correct_response: return 2.
3) Otherwise: return 0.

OUTPUT FORMAT:
- Output MUST be a single integer: "2" or "0".
- No extra words, labels, JSON, or code fences.
""".strip()

    user_prompt = f"""
survey_response: {survey_response}
correct_response: {correct_response}
""".strip()

    msg = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )

    raw = msg.choices[0].message.content.strip()
    print(f"[API RESPONSE PID={pid}] {raw}")

    try:
        return int(raw)
    except Exception:
        print("[WARN] Failed to parse GPT integer output, defaulting to 0")
        return 0


# ===================== PIPELINE STEPS =====================

def stack_video_summaries():
    dfs = []
    for file in VIDEO_FILES:
        try:
            df = pd.read_csv(file)
            df["source_file"] = os.path.basename(file)
            cols_to_drop = [c for c in ["video_name", "color_id"] if c in df.columns]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)
                print(f"Dropped {cols_to_drop} from {file}")
            dfs.append(df)
            print(f"Loaded {file} with shape {df.shape}")
        except Exception as e:
            print(f"Error loading {file}: {e}")

    if not dfs:
        raise RuntimeError("No video summary files could be loaded.")

    stacked_df = pd.concat(dfs, ignore_index=True)
    stacked_df.to_csv(VIDEO_SUMMARY_OUTPUT, index=False)
    print(f"Stacked video summary saved to {VIDEO_SUMMARY_OUTPUT} with shape {stacked_df.shape}")


def clean_qualtrics_raw():
    df = pd.read_csv(QUALTRICS_RAW, skiprows=[1, 2])

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    keep_cols = [
        "startdate",
        "adj_startdate",
        "consent",
        "q_recaptchascore",
        "mobile_phone",
        "sm_user",
        "age",
        "gender",
        "consent_ad_5t",
        "why_not_ad_5t",
        "ad_5t",
        "5t_brand",
        "consent_ad_10t",
        "why_not_ad_10t",
        "ad_10t",
        "10t_brand",
        "consent_ad_5y",
        "why_not_ad_5y",
        "ad_5y",
        "5y_brand",
        "consent_ad_10y",
        "why_not_ad_10y",
        "ad_10y",
        "10y_brand",
        "consent_vid_10ty",
        "why_not_vid_10ty",
        "ad_10ty",
        "10ty_brand",
        "consent_vid_10yt",
        "why_not_vid_10yt",
        "ad_10yt",
        "10yt_brand",
        "consent_vid_5t",
        "why_not_vid_5t",
        "last_5t",
        "l5t_creator",
        "l5t_content",
        "l5t_content_creator",
        "consent_vid_10t",
        "why_not_vid_10t",
        "last_10t",
        "l10t_creator",
        "l10t_content",
        "l10t_content_creator",
        "consent_vid_5y",
        "why_not_vid_5y",
        "last_5y",
        "l5y_creator",
        "l5y_content",
        "l5y_content_creator",
        "consent_vid_10y",
        "why_not_vid_10y",
        "last_10y",
        "l10y_creator",
        "l10y_content",
        "l10y_content_creator",
        "continuation_5",
        "continuation_tiktok",
        "continuation_youtube",
        "tiktok_buy",
        "youtube_buy",
        "tiktok_estimate",
        "youtube_estimate",
        "nationality",
        "prolific_pid",
        "treatment",
        "brands",
        "time_stamps",
        "total_ad_load",
        "total_ad_time_sec",
        "average_time_per_ad_sec",
        "last_ad_type",
        "claim_category",
        "pilot_number",
        "main_launch_number",
    ]

    final_cols = [c for c in keep_cols if c in df.columns]
    df_clean = df[final_cols]
    df_clean.to_csv(ATTENTION_CLEAN, index=False)
    print(f"Cleaned Qualtrics file saved to {ATTENTION_CLEAN} with columns: {list(df_clean.columns)}")


def merge_treatment_columns():
    df = pd.read_csv(ATTENTION_CLEAN)
    df.columns = df.columns.str.strip().str.lower()

    df = merge_columns(df, [
        "consent_ad_5t", "consent_ad_10t", "consent_ad_5y", "consent_ad_10y",
        "consent_vid_10ty", "consent_vid_10yt",
        "consent_vid_5t", "consent_vid_10t",
        "consent_vid_5y", "consent_vid_10y",
    ], "consent_treatment")

    df = merge_columns(df, [
        "why_not_ad_5t", "why_not_ad_10t", "why_not_ad_5y", "why_not_ad_10y",
        "why_not_vid_10ty", "why_not_vid_10yt",
        "why_not_vid_5t", "why_not_vid_10t",
        "why_not_vid_5y", "why_not_vid_10y",
    ], "why_not")

    df = merge_columns(df,
        ["ad_5t", "ad_10t", "ad_5y", "ad_10y", "ad_10ty", "ad_10yt"],
        "ad_recall",
    )

    df = merge_columns(df,
        ["5t_brand", "10t_brand", "5y_brand", "10y_brand", "10ty_brand", "10yt_brand"],
        "brand_recall",
    )

    df = merge_columns(df,
        ["last_5t", "last_10t", "last_5y", "last_10y"],
        "vid_recall",
    )

    df = merge_columns(df,
        ["l5t_creator", "l10t_creator", "l5y_creator", "l10y_creator"],
        "creator_recall",
    )

    df = merge_columns(df,
        ["l5t_content", "l10t_content", "l5y_content", "l10y_content"],
        "content_recall",
    )

    df = merge_columns(df,
        ["l5t_content_creator", "l10t_content_creator",
         "l5y_content_creator", "l10y_content_creator"],
        "content_creator_recall",
    )

    final_cols = [
        "startdate",
        "consent",
        "mobile_phone",
        "sm_user",
        "age",
        "gender",
        "continuation_tiktok",
        "continuation_youtube",
        "tiktok_buy",
        "youtube_buy",
        "tiktok_estimate",
        "youtube_estimate",
        "prolific_pid",
        "treatment",
        "consent_treatment",
        "why_not",
        "ad_recall",
        "brand_recall",
        "vid_recall",
        "creator_recall",
        "content_recall",
        "content_creator_recall",
    ]

    final_cols = [c for c in final_cols if c in df.columns]
    df_final = df[final_cols]
    df_final.to_csv(ATTENTION_MERGED_COLS, index=False)

    print(f"Merged treatment columns saved to {ATTENTION_MERGED_COLS}")
    print("Columns:", list(df_final.columns))


def merge_with_video_summary():
    att = pd.read_csv(ATTENTION_MERGED_COLS)
    vid = pd.read_csv(VIDEO_SUMMARY_OUTPUT)

    att.columns = att.columns.str.strip().str.lower()
    vid.columns = vid.columns.str.strip().str.lower()

    vid_keep = [
        "prolific_pid",
        "timestamps",
        "dwell_time",
        "ad_location",
        "creators",
        "contents",
        "brands",
        "products",
        "numbers",
        "hashtags",
        "interactions",
        "total_segments",
        "total_video_sec",
        "avg_time_per_segment_sec",
        "total_ad_count",
        "total_ad_time_sec",
        "avg_time_per_ad_sec",
        "above_designated_time",
        "percentage_relative_time",
    ]
    vid = vid[[c for c in vid_keep if c in vid.columns]]

    merged = att.merge(vid, on="prolific_pid", how="left")

    final_cols = [
        "startdate",
        "consent",
        "mobile_phone",
        "sm_user",
        "age",
        "gender",
        "continuation_tiktok",
        "continuation_youtube",
        "tiktok_buy",
        "youtube_buy",
        "tiktok_estimate",
        "youtube_estimate",
        "prolific_pid",
        "treatment",
        "consent_treatment",
        "why_not",
        "ad_recall",
        "brand_recall",
        "vid_recall",
        "creator_recall",
        "content_recall",
        "content_creator_recall",
        "timestamps",
        "dwell_time",
        "ad_location",
        "creators",
        "contents",
        "brands",
        "products",
        "numbers",
        "hashtags",
        "interactions",
        "total_segments",
        "total_video_sec",
        "avg_time_per_segment_sec",
        "total_ad_count",
        "total_ad_time_sec",
        "avg_time_per_ad_sec",
        "above_designated_time",
        "percentage_relative_time",
    ]

    final_cols = [c for c in final_cols if c in merged.columns]
    merged_final = merged[final_cols]
    merged_final.to_csv(MERGED_WITH_VIDEO, index=False)

    print(f"Merged survey+video saved to {MERGED_WITH_VIDEO}")
    print("Columns:", list(merged_final.columns))


def run_matching():
    df = pd.read_csv(MERGED_WITH_VIDEO)

    match_col = []
    analysis_col = []

    for idx, row in df.iterrows():
        row_num = idx + 1
        pid = s(row.get("prolific_pid"))
        treatment = s(row.get("treatment")).lower()

        print(f"\n--- Processing row {row_num} | PID {pid} | treatment = {treatment}")

        match = 0
        analysis = ""
        survey = ""
        correct = ""

        if treatment.endswith("ad"):
            ad_recall = s(row.get("ad_recall")).lower()
            print(f"[INFO] ad_recall = {ad_recall}")

            if ad_recall == "brand":
                correct_list = safe_list(row.get("brands"))
                survey = s(row.get("brand_recall"))

                if survey and correct_list:
                    print("Comparing survey and correct response...")
                    print(f"row {row_num}: survey response is {survey}")
                    print(f"correct response is {correct_list}")
                    match, analysis = call_openai_ad(survey, correct_list, pid)
                    print(f"matching with API call: {match}")
                else:
                    print("Comparing survey and correct response...")
                    print(f"row {row_num}: survey response is {survey}")
                    print(f"correct response is {correct_list}")
                    print("matching with API call: 0 (no API call – missing survey or brands list)")
            else:
                print("[SKIP] ad_recall is not 'brand', no API call for this row.")

        elif treatment.endswith("video"):
            vid_recall = s(row.get("vid_recall")).lower()
            print(f"[INFO] vid_recall = {vid_recall}")

            if vid_recall == "the topic/content":
                survey = s(row.get("content_recall"))
                correct = last_item(row.get("contents"))

            elif vid_recall == "the creator":
                survey = s(row.get("creator_recall"))
                correct = last_item(row.get("creators"))

            elif vid_recall == "both the creator and the topic/content":
                survey = s(row.get("content_creator_recall"))
                correct = f"{last_item(row.get('creators'))} {last_item(row.get('contents'))}".strip()

            print("Comparing survey and correct response...")
            print(f"row {row_num}: survey response is {survey}")
            print(f"correct response is {correct}")

            if survey and correct:
                match = call_openai_video(survey, correct, pid)
                analysis = ""
                print(f"matching with API call: {match}")
            else:
                print("matching with API call: 0 (no API call – missing survey or correct)")

        else:
            print("[SKIP] treatment does not end with 'ad' or 'video'.")
            print("Comparing survey and correct response...")
            print(f"row {row_num}: survey response is {survey}")
            print(f"correct response is {correct}")
            print("matching with API call: 0 (no applicable arm)")

        match_col.append(match)
        analysis_col.append(analysis)

    df["match"] = match_col
    df["1-analysis"] = analysis_col

    df.to_csv(FINAL_OUTPUT, index=False)
    print("\nProcess Complete")
    print("✅ FINAL FILE SAVED:", FINAL_OUTPUT)


def main():
    print("[STEP 1] Stacking video summaries...")
    stack_video_summaries()

    print("\n[STEP 2] Cleaning raw Qualtrics file...")
    clean_qualtrics_raw()

    print("\n[STEP 3] Merging treatment-specific columns...")
    merge_treatment_columns()

    print("\n[STEP 4] Merging survey with video summary...")
    merge_with_video_summary()

    print("\n[STEP 5] Running OpenAI-based matching...")
    run_matching()


if __name__ == "__main__":
    main()
