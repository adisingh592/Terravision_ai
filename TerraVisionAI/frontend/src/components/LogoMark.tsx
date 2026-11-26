import React from "react";

interface LogoMarkProps {
  size?: number;
}

/**
 * Minimal independent TerraVision AI mark: stylized horizon lens & terrain contours.
 */
export const LogoMark: React.FC<LogoMarkProps> = ({ size = 24 }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 28 28"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
  >
    <rect x="2" y="2" width="24" height="24" rx="8" fill="#E7F1FF" />
    <path
      d="M6.5 18.5C9.2 14.5 11.4 13 13.8 15.2C15.9 17.1 17.8 13.2 21.5 10.5"
      stroke="#4285F4"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    <path
      d="M7 21.5C10.5 19.5 13.5 19.2 16.5 20.5C18.5 21.3 20.2 20.5 21.5 19.2"
      stroke="#8AB4F8"
      strokeWidth="1.6"
      strokeLinecap="round"
    />
    <circle cx="19.5" cy="8.5" r="1.8" fill="#4285F4" />
  </svg>
);
