// Android library: the Kotlin wrapper plus librlx_speech_ffi.so for each ABI in
// src/main/jniLibs (scripts/build-android.sh puts it there).
plugins {
    // No versions: an app that includes this module has its own. Built alone, the ones in
    // settings.gradle.kts apply.
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.rlx.speech"
    compileSdk = 35
    defaultConfig {
        minSdk = 26
        consumerProguardFiles("consumer-rules.pro")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}
