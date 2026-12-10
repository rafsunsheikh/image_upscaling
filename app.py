import streamlit as st

from upscaler import MODELS, decode_image, encode_png, load_model


@st.cache_resource
def get_model(label):
    # Load each model once, not on every click.
    return load_model(label)


def main():
    model_selection = st.selectbox("Select Model", list(MODELS))
    st.title("Image Upscaling with " + model_selection)

    # File uploader
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            image = decode_image(uploaded_file.read())
        except ValueError as err:
            st.error(str(err))
            return

        # Upscale the image
        upscaled_image = get_model(model_selection).upsample(image)

        # OpenCV images are BGR, so tell Streamlit; otherwise reds and blues swap.
        st.image(
            [image, upscaled_image],
            caption=[
                f"Original Image ({image.shape[1]}x{image.shape[0]})",
                f"Upscaled Image ({upscaled_image.shape[1]}x{upscaled_image.shape[0]})",
            ],
            width=300,
            channels="BGR",
        )

        # The download button needs file bytes, not a raw pixel array.
        st.markdown("### Download Upscaled Image")
        st.download_button(
            "Download",
            encode_png(upscaled_image),
            file_name="upscaled_image.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
