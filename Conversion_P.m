%Conversion from RGB to Greyscale to Binary
I = imread("Coin_Washer_1.jpg");
I1 = rgb2gray(I);
I2 = imbinarize(I1);
I3 = ~imbinarize(I1);
subplot(2,2,1); imshow(I);
subplot(2,2,2); imshow(I1);
subplot(2,2,3); imshow(I2);
subplot(2,2,4); imshow(I3);